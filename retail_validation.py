"""Portfolio review improvements: repeat temporal tests and cancellation sensitivity.

Run in project: python retail_validation.py
Reads existing CSVs + polished dashboard; with the original workbook (default),
also tests matching windows and a time-aware adjusted-demand sensitivity.
Writes retail_validation_results/, retail_dashboard_reviewed.html, README_reviewed.md.
Use --skip-raw to perform only checks on existing saved results.
"""
from argparse import ArgumentParser
from pathlib import Path
import json
import platform
import openpyxl
import numpy as np
import pandas as pd
from retail_analysis_refactored import (SHEETS,load_sheet,complete_periods,classify_demand,
    optimize,forecast,evaluate_forecast)
from retail_extended import records
from retail_cancellations import prepare,find_pairs,summarize

ROOT=Path(__file__).resolve().parent
ORIGINS=(24,28,32,36,40)
WINDOWS=(15,30,60,120)

def weekly_matrix(path):
    frame=pd.read_csv(path,dtype={"SKU":str}).set_index("SKU")
    frame.columns=pd.PeriodIndex(frame.columns,freq="W-SUN")
    frame=frame.astype(float)
    if len(frame.columns)!=52 or not frame.index.is_unique or not frame.columns.is_monotonic_increasing:
        raise ValueError(f"Expected ordered 52-week matrix: {path}")
    if not np.isfinite(frame.to_numpy()).all() or (frame<0).any().any():
        raise ValueError("Non-finite or negative demand")
    return frame

def evaluate_fold(train,valid,history,test,origin,scenario):
    """Tune on validation only; common training-known SKU cohort; fixed 12-week predictions."""
    assert train.index.equals(valid.index) and train.index.equals(history.index) and train.index.equals(test.index)
    assert train.columns.max()<valid.columns.min() and history.columns.max()<test.columns.min()
    known=train.sum(axis=1)>0
    all_units=float(test.to_numpy().sum())
    excluded_units=float(test.loc[~known].to_numpy().sum())
    coverage={"scenario":scenario,"origin":origin,"train_weeks":train.shape[1],"validation_weeks":valid.shape[1],
       "test_weeks":test.shape[1],"known_skus":int(known.sum()),"excluded_skus":int((~known).sum()),
       "excluded_test_units":excluded_units,"all_test_units":all_units,
       "excluded_unit_share":100*excluded_units/all_units if all_units else None,
       "test_start":str(test.columns.min()),"test_end":str(test.columns.max())}
    train,valid,history,test=[x.loc[known] for x in (train,valid,history,test)]
    if not len(train):raise ValueError("No training-known products")
    h=test.shape[1]
    global_grid=optimize(train,valid,global_grid=True)
    best=global_grid.sort_values("MAE",kind="stable").groupby("Model",sort=False).head(1)
    predictions={"Naive":forecast(history,"Naive",1,h),
                 "Median":np.repeat(np.median(history.to_numpy(),axis=1)[:,None],h,axis=1)}
    for _,r in best.iterrows():
        predictions[r.Model]=forecast(history,r.Model,r.Parameter,h)
    features=classify_demand(train,"active_weeks")
    adaptive=np.full(test.shape,np.nan)
    chosen=[]
    for group in features.DemandType.unique():
        sel=features.DemandType.eq(group)
        g=optimize(train.loc[sel],valid.loc[sel])
        r=g.sort_values("MAE",kind="stable").iloc[0]
        adaptive[sel.to_numpy()]=forecast(history.loc[sel],r.Model,r.Parameter,h)
        chosen.append({"scenario":scenario,"origin":origin,"DemandType":group,"Model":r.Model,"Parameter":r.Parameter,"validation_MAE":r.MAE})
    predictions["Adaptive"]=adaptive
    rows=[]
    for model,pred in predictions.items():
        assert pred.shape==test.shape and np.isfinite(pred).all() and (pred>=0).all()
        score=evaluate_forecast(test,pred)
        actual=test.to_numpy()
        rows.append({"scenario":scenario,"origin":origin,"model":model,**score,
          "observations":test.size,"actual_units":float(actual.sum()),
          "absolute_error_sum":float(np.abs(pred-actual).sum()),"squared_error_sum":float(((pred-actual)**2).sum()),
          "signed_error_sum":float((pred-actual).sum())})
    return rows,coverage,chosen

def rolling(weekly):
    result=[];coverage=[];params=[]
    for origin in ORIGINS:
        print(f"  Rolling origin {origin}/52 (training {origin-8}, validation 8, test 12)",flush=True)
        a,b,c=evaluate_fold(weekly.iloc[:,:origin-8],weekly.iloc[:,origin-8:origin],
             weekly.iloc[:,:origin],weekly.iloc[:,origin:origin+12],origin,"reported")
        result.extend(a);coverage.append(b);params.extend(c)
    return pd.DataFrame(result),pd.DataFrame(coverage),pd.DataFrame(params)

def pool_scores(rows):
    """Descriptive pooled scores across overlapping test origins, not independent samples."""
    pool=rows.groupby("model").agg(observations=("observations","sum"),actual_units=("actual_units","sum"),
        absolute_error_sum=("absolute_error_sum","sum"),squared_error_sum=("squared_error_sum","sum"),
        signed_error_sum=("signed_error_sum","sum")).reset_index()
    pool["MAE"]=pool.absolute_error_sum/pool.observations
    pool["RMSE"]=np.sqrt(pool.squared_error_sum/pool.observations)
    pool["WAPE"]=100*pool.absolute_error_sum/pool.actual_units.replace(0,np.nan)
    pool["Bias"]=pool.signed_error_sum/pool.observations
    return pool.sort_values("MAE")

def verify_original(rolling_rows,previous):
    original=rolling_rows.loc[rolling_rows.origin.eq(40)].set_index("model")
    previous=previous.copy()
    previous["key"]=previous.Model.map(lambda m:"Adaptive" if m.startswith("Adaptive") else "MA" if m.startswith("MA") else m)
    for _,r in previous.iterrows():
        for metric in ("MAE","RMSE","WAPE","Bias"):
            if not np.isclose(original.loc[r.key,metric],r[metric],atol=1e-8,rtol=1e-8):
                raise ValueError(f"Final origin differs from previous {r.key} {metric}")
    print("  Original holdout reproduced: PASSED",flush=True)

def shortlist(stats):
    a=stats.loc[stats.Category.eq("A")&stats.CV.notna()].copy()
    threshold=float(a.CV.quantile(.75)) if len(a) else None
    subset=a.loc[a.CV.ge(threshold)].sort_values("revenue",ascending=False) if threshold is not None else a
    return {"a_count":len(a),"az_count":int(a.XYZ.eq("Z").sum()),"threshold_cv":threshold,
        "shortlist_count":len(subset),"top":records(subset[["SKU","description","revenue","CV","active_months","DemandType"]].head(20))}
    
def sensitivity(merch,before):
    result=[]
    for w in WINDOWS:
        pairs,stats=find_pairs(merch,w)
        adjusted_gross=before["gross_sales"]-stats["matched_value"]
        adjusted_ret=before["return_value"]-stats["matched_value"]
        adjusted_units=before["units_sold"]-stats["matched_units"]
        adjusted_returned=before["returned_units"]-stats["matched_units"]
        result.append({"minutes":w,**stats,"adjusted_gross":adjusted_gross,"adjusted_return_value":adjusted_ret,
             "net_sales":adjusted_gross-adjusted_ret,
             "value_return_rate":100*adjusted_ret/adjusted_gross if adjusted_gross else None,
             "unit_return_rate":100*adjusted_returned/adjusted_units if adjusted_units else None})
        assert np.isclose(result[-1]["net_sales"],before["net_sales"],atol=.02,rtol=0)
        print(f"  {w} min: {stats['matched_pairs']} matched pairs, £{stats['matched_value']:,.2f}",flush=True)
    return pd.DataFrame(result)

def raw_weekly(df,weekly):
    code=df.StockCode.astype(str).str.strip().str.upper()
    sale=code.str.fullmatch(r"[0-9]{5}[A-Z]*")&df.Invoice.astype(str).str.isnumeric()&(df.Quantity>0)&(df.Price>0)
    sales=df.loc[sale,["Invoice","Quantity","InvoiceDate"]].copy()
    sales["SKU"]=code.loc[sales.index]
    sales["Week"]=sales.InvoiceDate.dt.to_period("W-SUN")
    sales["invoice_key"]=sales.Invoice.astype(str)
    sales=sales.loc[sales.Week.isin(weekly.columns)]
    matrix=sales.pivot_table(index="SKU",columns="Week",values="Quantity",aggfunc="sum",fill_value=0).reindex(index=weekly.index,columns=weekly.columns,fill_value=0)
    np.testing.assert_allclose(matrix.to_numpy(dtype=float),weekly.to_numpy(dtype=float),rtol=0,atol=0)
    return sales

def adjusted_asof(merch,sales,weekly,cutoff):
    """Remove only exact full rapid cancellations knowable at the exclusive cutoff.
    Recompute the candidate graph on truncated complete-month transactions; a
    candidate is never inferred using an invoice that occurs after this cutoff.
    """
    sub=merch.loc[merch.InvoiceDate<cutoff]
    pairs,_=find_pairs(sub,60)
    removed=sales.loc[sales.invoice_key.isin(set(pairs.sale_invoice)) & (sales.InvoiceDate<cutoff)]
    correction=removed.pivot_table(index="SKU",columns="Week",values="Quantity",aggfunc="sum",fill_value=0).reindex(index=weekly.index,columns=weekly.columns,fill_value=0)
    # Return only observed weeks; future values in weekly are never passed to fitting.
    adjusted=weekly-correction
    if (adjusted<0).any().any():raise ValueError("Negative adjusted sale units")
    return adjusted

def adjusted_holdout(df,merch,weekly):
    """Final origin 40. Recompute matching as of training/validation/test boundaries.
    Refit on then-known adjusted history. Validation/test targets are measured
    retrospectively as of their respective ends. Report different target caveat.
    """
    sales=raw_weekly(df,weekly)
    c_train=weekly.columns[32].start_time
    c_valid=weekly.columns[40].start_time
    c_test=(weekly.columns[-1]+1).start_time
    train_snapshot=adjusted_asof(merch,sales,weekly,c_train)
    history_snapshot=adjusted_asof(merch,sales,weekly,c_valid)
    test_snapshot=adjusted_asof(merch,sales,weekly,c_test)
    train=train_snapshot.iloc[:,:32]
    valid=history_snapshot.iloc[:,32:40]
    history=history_snapshot.iloc[:,:40]
    test=test_snapshot.iloc[:,40:]
    rows,coverage,params=evaluate_fold(train,valid,history,test,40,"adjusted_asof")
    # Match the evaluation cohort to the earlier adjusted eligibility (avoid
    # comparing differences caused purely by a different set of SKUs).
    same=weekly.loc[:,train.columns].sum(axis=1)>0
    same &= train.sum(axis=1)>0
    same_rows,same_coverage,_=evaluate_fold(weekly.loc[same].iloc[:,:32],weekly.loc[same].iloc[:,32:40],
        weekly.loc[same].iloc[:,:40],weekly.loc[same].iloc[:,40:],40,"reported_common")
    adjusted_rows,_,_=evaluate_fold(train.loc[same],valid.loc[same],history.loc[same],test.loc[same],40,"adjusted_common")
    return pd.DataFrame(rows+same_rows+adjusted_rows),coverage,pd.DataFrame(params)

def narrative(data):
    a,b=[r["summary"] for r in data["extended"]]
    aa,bb=[r["summary"] for r in data["adjusted"]]
    def change(x,y):return 100*(y/x-1) if x else None
    return {"gross_change":change(a["gross_sales"],b["gross_sales"]),
      "net_change":change(a["net_sales"],b["net_sales"]),
      "orders_change":change(a["orders"],b["orders"]),
      "units_change":change(a["units_sold"],b["units_sold"]),
      "average_order_change":change(a["gross_sales"]/a["orders"],b["gross_sales"]/b["orders"]),
      "average_price_change":change(a["gross_sales"]/a["units_sold"],b["gross_sales"]/b["units_sold"]),
      "units_per_order_change":change(a["units_sold"]/a["orders"],b["units_sold"]/b["orders"]),
      "reported_rates":[a["value_return_rate"],b["value_return_rate"]],
      "adjusted_rates":[aa["value_return_rate"],bb["value_return_rate"]],
      "uk_net":[next(x["net_sales"] for x in r["countries"] if x["Country"]=="United Kingdom") for r in data["extended"]]}

def write_reviewed_html(source,output,review):
    html=source.read_text(encoding="utf-8")
    a="const DATA=";b=";\nlet year="
    i=html.index(a)+len(a);j=html.index(b,i)
    data=json.loads(html[i:j]);data["review"]=review
    raw=json.dumps(data,ensure_ascii=False,separators=(",",":"),allow_nan=False).replace("<","\\u003c")
    html=html[:i]+raw+html[j:]
    markers=[
      ('<button data-page="forecast" aria-selected="false">Forecasting</button>',
       '<button data-page="forecast" aria-selected="false">Forecasting</button><button data-page="review" aria-selected="false">Validation</button>'),
      ('({overview,products,forecast,quality,method,geo,leaders,returns,cancelAudit}[page])();',
       '({overview,products,forecast,quality,method,geo,leaders,returns,cancelAudit,review:reviewPage}[page])();'),
      ('function render(){',REVIEW_JS+"\nfunction render(){"),
      ('<strong>Business takeaway.</strong> Prioritize return investigations alongside sales growth. Review the high-value volatile SKUs in Products, and avoid interpreting revenue as margin without cost data.',
       '<strong>Business takeaway.</strong> Revenue increased despite fewer orders and fewer units; higher average realized prices may reflect product mix. Reported return value rate rose, but after matching rapid full cancellations it fell. See Validation for both scenarios, forecast coverage and limitations.'),
      ('<li>Review major product returns, particularly where their value is growing faster than gross sales.</li>',
       '<li>Compare reported and adjusted return rates; investigate unmatched returns and large rapid cancellations separately. Do not equate return records with product defects.</li>'),
      ('<h2>Source and reproducibility</h2>','<h2>Independent review follow-up</h2><p>Validation uses five expanding-history origins, eight-week internal tuning and twelve-week fixed-horizon evaluation; origins overlap. The original holdout is reproduced. Median and Naive are baselines. Cold-start volume is reported. Where the source workbook is available, cancellation windows and as-of adjusted-demand sensitivity are tested. Results are retrospective robustness checks, not independent trials or proof of inventory savings.</p><h2>Source and reproducibility</h2>')]
    for old,new in markers:
        if html.count(old)!=1:raise ValueError("Unexpected polished dashboard marker: "+old[:70])
        html=html.replace(old,new,1)
    # Existing overview: retain original gross KPI, but make the reported/adjusted story visible near the top.
    old='out+=\'<div class="layout">\'+panel("Monthly performance"'
    if html.count(old)!=1:raise ValueError("Overview marker mismatch")
    html=html.replace(old,'out+=reviewOverviewNote();\n '+old,1)
    # Avoid falsely describing the mixed validation screen as reported-only.
    html=html.replace('!active&&page!=="method"&&page!=="cancelAudit"','!active&&page!=="method"&&page!=="cancelAudit"&&page!=="review"',1)
    output.write_text(html,encoding="utf-8")

def write_readme(path,review):
    n=review["narrative"]
    years=review["years"]
    lines=["# Retail Intelligence — Online Retail II","",
     "A reproducible, exploratory retail analytics case study, not a production inventory system.","",
     "## Findings","",
     f"- Comparable gross merchandise sales changed {n['gross_change']:+.2f}% and net sales {n['net_change']:+.2f}%, while distinct sale invoices changed {n['orders_change']:+.2f}% and units sold {n['units_change']:+.2f}%. Average realized unit value changed {n['average_price_change']:+.2f}%; price and assortment-mix effects are not separately identified.",
     f"- Reported return value rate: {n['reported_rates'][0]:.2f}% → {n['reported_rates'][1]:.2f}%; adjusted under the 60-minute exact-match scenario: {n['adjusted_rates'][0]:.2f}% → {n['adjusted_rates'][1]:.2f}%. Matched sale and cancellation amounts offset, leaving net merchandise sales unchanged. These are analytical sensitivity scenarios, not verified physical return rates.",
     "- SKU 23166 had a large sale and cancellation within 16 minutes; the matching signature is strongly consistent with cancellation, not sufficient evidence of a defect.",
     "- The UK is the dominant market; reported UK net merchandise sales changed from £{:,.2f} to £{:,.2f}. Investigate market concentration and volumes before interpreting profit.".format(*n["uk_net"]),"",
     "## Forecast evaluation","",
     "Five expanding-history origins (weeks 24, 28, 32, 36, 40) use an 8-week internal validation window and a fixed 12-week test. Retune models at each origin; classify SKUs using the training portion only. Test windows overlap and the original holdout was explored previously; pooled scores are descriptive robustness checks, not independent replications.","",
     "| Period | Adaptive pooled MAE | Median pooled MAE | SES pooled MAE | Naive pooled MAE | Final excluded test-volume share |",
     "|---|---:|---:|---:|---:|---:|"]
    for y in years:
        p={r["model"]:r for r in y["pooled"]};last=y["coverage"][-1]
        lines.append(f"| {y['sheet']} | {p['Adaptive']['MAE']:.4f} | {p['Median']['MAE']:.4f} | {p['SES']['MAE']:.4f} | {p['Naive']['MAE']:.4f} | {last['excluded_unit_share']:.2f}% |")
    lines+=["","Adaptive is not automatically preferred over simpler models. High errors, underprediction and cold-start exclusions constrain use. Reported and adjusted target errors are not directly comparable because target values differ.","",
      "## Reproduce","","Runtime versions for this execution: "+", ".join(f"{k} {v}" for k,v in review["versions"].items())+".","",
      "Source: [UCI Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii). Download the workbook to `data/online_retail_II.xlsx`. Install pandas, numpy and openpyxl in a virtual environment. Run from the project directory:","",
      "```bash","python retail_analysis_refactored.py","python retail_extended.py","python retail_cancellations.py","python retail_dashboard_polish.py","python retail_validation.py","```","",
      "The first dashboard snapshot `retail_dashboard.html` must accompany these scripts; it was built from the original CSV exports. The extended, cancellation, polish and review scripts transform snapshots. Open `retail_dashboard_reviewed.html` offline. `retail_validation.py --skip-raw` repeats rolling validation without the workbook; 15/30/60/120-minute sensitivity and time-aware adjusted forecast require the workbook. All original files and reported results are preserved.","",
      "## Limitations and recommendations","",
      "- Worksheet dates overlap; compare non-overlapping complete months for economics, not the sum of both sheets. Merchandise code rules can omit goods; financial measures exclude non-merchandise and are not audited accounting revenue or profit.",
      "- Matching requires exact full merchandise invoice signatures, identified customer, country and mutually unique chronological candidates. Unmatched, partial, missing-ID and ambiguous cases remain. Confirm with source-system cancellation/reason fields before operational use.",
      "- Sales are not true demand: stockouts, cost, margins, lead times and returns reasons are unknown. Do not infer inventory savings or product defects.",
      "- Prioritize high-revenue volatile items through an exploratory top-quartile CV shortlist within A, not the almost universal AZ label. Validate thresholds against operational costs.",
      "- Investigate declining order/volume metrics, UK market concentration, cancellation processing and cold-start forecasting coverage.",
      "- Map source: Natural Earth v4.1.0 via QGIS, simplified; ambiguously regional country labels not assigned to a single polygon.",""]
    path.write_text("\n".join(lines),encoding="utf-8")

def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--results",type=Path,default=ROOT/"retail_results")
    parser.add_argument("--dashboard",type=Path,default=ROOT/"retail_dashboard_polished.html")
    parser.add_argument("--input",type=Path,default=ROOT/"data"/"online_retail_II.xlsx")
    parser.add_argument("--output",type=Path,default=ROOT/"retail_validation_results")
    parser.add_argument("--html",type=Path,default=ROOT/"retail_dashboard_reviewed.html")
    parser.add_argument("--readme",type=Path,default=ROOT/"README_reviewed.md")
    parser.add_argument("--skip-raw",action="store_true")
    args=parser.parse_args()
    if args.html.resolve()==args.dashboard.resolve():raise ValueError("Don't overwrite input dashboard")
    args.output.mkdir(parents=True,exist_ok=True)
    text=args.dashboard.read_text(encoding="utf-8")
    data=json.loads(text.split("const DATA=",1)[1].split(";\nlet year=",1)[0])
    review={"narrative":narrative(data),"years":[],"raw_checks":not args.skip_raw,"versions":{"Python":platform.python_version(),"pandas":pd.__version__,"numpy":np.__version__,"openpyxl":openpyxl.__version__}}
    book=None if args.skip_raw else pd.ExcelFile(args.input)
    try:
        for i,sheet in enumerate(SHEETS):
            print("\n"+sheet+" — independent-review follow-up",flush=True)
            folder=args.results/sheet.replace(" ","_");out=args.output/sheet.replace(" ","_");out.mkdir(exist_ok=True)
            weekly=weekly_matrix(folder/"weekly_demand.csv")
            rows,coverage,params=rolling(weekly)
            verify_original(rows,pd.read_csv(folder/"test_model_comparison.csv"))
            pool=pool_scores(rows)
            rows.to_csv(out/"rolling_metrics.csv",index=False);coverage.to_csv(out/"coverage.csv",index=False)
            pool.to_csv(out/"rolling_pooled.csv",index=False);params.to_csv(out/"rolling_segment_parameters.csv",index=False)
            ss=shortlist(pd.read_csv(folder/"sku_segmentation.csv",dtype={"SKU":str}))
            pd.DataFrame(ss["top"]).to_csv(out/"exploratory_risk_shortlist.csv",index=False)
            obj={"sheet":sheet,"rolling":records(rows),"coverage":records(coverage),"pooled":records(pool),"shortlist":ss}
            print(pool[["model","MAE","RMSE","WAPE","Bias"]].round(4).to_string(index=False),flush=True)
            print("Cold-start test volume excluded (final origin):",round(coverage.iloc[-1].excluded_unit_share,2),"%",flush=True)
            if book is not None:
                df=load_sheet(book,sheet);merch,d,months=prepare(df);before=summarize(d,sheet,months)
                before_expected=data["extended"][i]["summary"]
                assert all(np.isclose(before[k],before_expected[k],atol=.02,rtol=0) for k in ("gross_sales","return_value","net_sales"))
                print("  Cancellation window sensitivity",flush=True)
                ws=sensitivity(merch,before);ws.to_csv(out/"cancellation_sensitivity.csv",index=False);obj["windows"]=records(ws)
                expected=data["cancellation_audits"][i]["stats"]
                sixty=ws.loc[ws.minutes.eq(60)].iloc[0]
                assert sixty.matched_pairs==expected["matched_pairs"] and np.isclose(sixty.matched_value,expected["matched_value"],rtol=0,atol=.02)
                print("  Adjusted-demand experiment (as of each boundary)",flush=True)
                adjusted,cov,p=adjusted_holdout(df,merch,weekly)
                adjusted.to_csv(out/"adjusted_forecast_sensitivity.csv",index=False);p.to_csv(out/"adjusted_parameters.csv",index=False)
                pd.DataFrame([cov]).to_csv(out/"adjusted_coverage.csv",index=False)
                obj["adjusted_forecast"]=records(adjusted);obj["adjusted_coverage"]=cov
                del df,merch,d
            review["years"].append(obj)
    finally:
        if book is not None:book.close()
    (args.output/"review_summary.json").write_text(json.dumps(review,ensure_ascii=False,allow_nan=False,indent=2),encoding="utf-8")
    write_reviewed_html(args.dashboard,args.html,review)
    write_readme(args.readme,review)
    print("\nREVIEW IMPROVEMENTS COMPLETE")
    print("Results:",args.output.resolve(),"\nDashboard:",args.html.resolve(),"\nREADME:",args.readme.resolve())


REVIEW_JS = r"""const reviewData=()=>DATA.review;
const scoreDisplay=x=>x==null?"—":n(x,2);
function reviewOverviewNote(){
 const r=reviewData().narrative,a=r.reported_rates,b=r.adjusted_rates;
 return '<div class="callout" style="margin:0 0 16px"><strong>Review finding · volume versus value.</strong> Across the two comparable years, gross sales '+(r.gross_change>=0?"rose ":"fell ")+n(Math.abs(r.gross_change),2)+'% while orders changed '+n(r.orders_change,2)+'% and units '+n(r.units_change,2)+'%. Reported return rate '+pct(a[0])+' → '+pct(a[1])+'; adjusted '+pct(b[0])+' → '+pct(b[1])+'. The reversal depends on the matching rule. <button class="market-link" type="button" id="openValidation" onclick="page=\'review\';render()">View validation</button></div>';
}
function reviewPage(){
 const all=reviewData(),r=all.years[year],b=all.narrative,final=r.coverage.at(-1),summary=DATA.extended[year].summary;
 let out=title("Validation & business findings","Independent-review follow-up · retrospective robustness checks.",summary.start+" – "+summary.end+"<br>Both return scenarios");
 out+='<div class="kpis">'+kpi("Orders · YoY",n(b.orders_change,2)+"%","Distinct sale invoices")+kpi("Units sold · YoY",n(b.units_change,2)+"%","12 complete months")+kpi("Gross sales · YoY",(b.gross_change>=0?"+":"")+n(b.gross_change,2)+"%","Reported transactions")+kpi("Final test volume excluded",pct(final.excluded_unit_share),"Unknown at initial training")+'</div>';
 out+='<div class="layout equal">'+panel("Return rate: the conclusion depends on the scenario","Two comparable 12-month periods · not physical return rates",table(["Scenario","2009–2010","2010–2011","Change (pp)"],[["Reported",pct(b.reported_rates[0]),pct(b.reported_rates[1]),n(b.reported_rates[1]-b.reported_rates[0],2)],["Adjusted (60 min)",pct(b.adjusted_rates[0]),pct(b.adjusted_rates[1]),n(b.adjusted_rates[1]-b.adjusted_rates[0],2)]]))+panel("Volume and realized value","Year-on-year changes · reported transactions",table(["Metric","Change"],[["Gross sales",pct(b.gross_change)],["Net sales",pct(b.net_change)],["Distinct orders",pct(b.orders_change)],["Units sold",pct(b.units_change)],["Average order value",pct(b.average_order_change)],["Average realized value / unit",pct(b.average_price_change)],["Units / order",pct(b.units_per_order_change)]])+'<p class="meta">Realized price changes may reflect assortment mix, not solely price increases.</p>')+'</div>';
 out+='<div class="layout">'+panel("Rolling-origin forecast benchmark","Pooled descriptive MAE across 5 overlapping 12-week tests",barRows(r.pooled.map(x=>({label:x.model,value:x.MAE,color:x.model==="Adaptive"?green:gray})),Math.max(...r.pooled.map(x=>x.MAE)),scoreDisplay))+panel("Model comparison","Same cohort within each origin; tuning on validation only",table(["Model","MAE","RMSE","WAPE","Bias"],r.pooled.map(x=>[esc(x.model),n(x.MAE,2),n(x.RMSE,2),pct(x.WAPE),n(x.Bias,2)])))+'</div>';
 const origins=r.coverage.map(x=>x.origin),byModel=k=>origins.map(o=>r.rolling.find(x=>x.origin===o&&x.model===k)?.MAE??0);
 out+='<div class="layout">'+panel("Performance across origins","MAE by forecast origin; overlapping tests are not independent",chartMarkup("reviewMAE",[["Adaptive",green],["Median",gold],["SES",gray],["Naive","#8a687b"]]))+panel("Cold-start coverage","Excluded volume is observed test sales, not just SKU count",table(["Origin","Known SKUs","Excluded SKUs","Excluded units","Excluded share"],r.coverage.map(x=>[n(x.origin),n(x.known_skus),n(x.excluded_skus),n(x.excluded_test_units),pct(x.excluded_unit_share)])))+'</div>';
 out+='<div class="note">Forecasts are fixed-horizon level forecasts. Five origins reduce dependence on a single split but overlap, and the original holdout was previously explored. No statistical superiority or inventory savings established. Negative bias indicates underforecasting.</div>';
 if(r.windows){
 out+='<section class="panel wide"><div class="panelhead"><div><h2>Matching window sensitivity</h2><p>Full merchandise invoice matching · independently rerun for each time window</p></div></div>'+table(["Minutes","Matched pairs","Ambiguous returns","Matched value","Adjusted return rate","Net sales"],r.windows.map(x=>[n(x.minutes),n(x.matched_pairs),n(x.ambiguous_return_invoices),money(x.matched_value,2),pct(x.value_return_rate),money(x.net_sales,2)]))+'</section>';
 let common=r.adjusted_forecast.filter(x=>x.scenario.endsWith("_common"));
 out+='<section class="panel wide"><div class="panelhead"><div><h2>Adjusted demand experiment · final origin</h2><p>Recompute cancellations as of each cutoff. Common training-known SKUs; target volumes differ.</p></div></div>'+table(["Scenario","Model","MAE","RMSE","WAPE","Bias","Actual units"],common.map(x=>[esc(dash(x.scenario)),esc(x.model),n(x.MAE,2),n(x.RMSE,2),pct(x.WAPE),n(x.Bias,2),n(x.actual_units)]))+'<p class="meta">No future cancellations enter fitted historical snapshots. Matching is restricted to the same complete-month window as the cancellation audit; forecast-week days outside it remain unchanged. Different target definitions mean error changes cannot be interpreted as a pure model improvement.</p></section>';
 }else out+='<div class="note">Raw workbook checks (window sensitivity and time-aware adjusted forecasts) were not run in this snapshot. Run the validation script with the original workbook to include them.</div>';
 const sh=r.shortlist;
 out+=panel("Exploratory merchandise priority list","Top revenue items in the highest CV quartile within ABC A; not an optimized inventory decision",'<p class="meta" style="margin-bottom:12px">The original AZ label covers '+n(sh.az_count)+' of '+n(sh.a_count)+' class A items. CV threshold '+n(sh.threshold_cv,2)+'%; shortlist '+n(sh.shortlist_count)+' items. Inspect high-value variations using stock, costs and lead times before action.</p>'+table(["SKU","Description","Gross sales","Monthly CV","Active months"],sh.top.map(x=>[esc(x.SKU),'<span style="white-space:normal">'+esc(x.description)+'</span>',money(x.revenue),pct(x.CV),n(x.active_months)])));
 main.innerHTML=out;
 lineChart("reviewMAE",origins.map(String),[{name:"Adaptive",color:green,values:byModel("Adaptive")},{name:"Median",color:gold,values:byModel("Median")},{name:"SES",color:gray,values:byModel("SES")},{name:"Naive",color:"#8a687b",values:byModel("Naive")}],n,n);
}
"""

if __name__ == "__main__":
    main()
