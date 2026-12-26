"""Finalize the audited Retail Intelligence case without overwriting earlier results.

Run from the existing project: python retail_finalize.py
Requires completed retail_validation.py outputs and source workbook.
--skip-raw creates a preliminary revision without the corrected raw experiment.
"""
from argparse import ArgumentParser
from pathlib import Path
import copy
import json
import shutil
import numpy as np
import pandas as pd
from retail_analysis_refactored import SHEETS, load_sheet, evaluate_forecast
from retail_cancellations import find_pairs
from retail_extended import records
from retail_validation import (weekly_matrix, raw_weekly, adjusted_asof,
                               evaluate_fold, pool_scores, write_readme)

ROOT=Path(__file__).resolve().parent

def split_coverage(weekly, origin):
    """Distinguish validation-new products from actually unseen at issue date."""
    train=weekly.iloc[:,:origin-8]
    history=weekly.iloc[:,:origin]
    test=weekly.iloc[:,origin:origin+12]
    train_known=train.sum(axis=1)>0
    known_at_issue=history.sum(axis=1)>0
    new=known_at_issue & ~train_known
    cold=~known_at_issue
    total=float(test.to_numpy().sum())
    val_units=float(test.loc[new].to_numpy().sum())
    cold_units=float(test.loc[cold].to_numpy().sum())
    # Fallback: average weekly sales since first positive observed week; no future data.
    h=history.loc[new].to_numpy()
    a=test.loc[new].to_numpy()
    if len(h):
        start=(h>0).argmax(axis=1)
        level=h.sum(axis=1)/(origin-start)
        p=np.repeat(level[:,None],test.shape[1],axis=1)
    else:p=np.empty_like(a)
    err=p-a
    stats={"observations":int(a.size),"actual_units":float(a.sum()),
           "absolute_error_sum":float(np.abs(err).sum()),
           "squared_error_sum":float((err**2).sum()),"signed_error_sum":float(err.sum())}
    coverage={"origin":origin,"training_known_skus":int(train_known.sum()),
         "validation_new_skus":int(new.sum()),"unseen_at_issue_skus":int(cold.sum()),
         "validation_new_units":val_units,"unseen_at_issue_units":cold_units,
         "validation_new_share":100*val_units/total if total else None,
         "unseen_at_issue_share":100*cold_units/total if total else None,
         "covered_share":100*(total-cold_units)/total if total else None,
         "fallback_MAE":stats["absolute_error_sum"]/a.size if a.size else None}
    return coverage,stats

def expanded_benchmark(weekly, rolling):
    """Add common launch fallback to all models on the same issue-known cohort."""
    covers=[]; expanded=[]
    for origin in sorted({x["origin"] for x in rolling}):
        c,extra=split_coverage(weekly,origin);covers.append(c)
        for row in rolling:
            if row["origin"]!=origin:continue
            r=dict(row)
            for k,v in extra.items():r[k]+=v
            r["MAE"]=r["absolute_error_sum"]/r["observations"]
            r["RMSE"]=(r["squared_error_sum"]/r["observations"])**.5
            r["WAPE"]=100*r["absolute_error_sum"]/r["actual_units"] if r["actual_units"] else None
            r["Bias"]=r["signed_error_sum"]/r["observations"]
            r["scenario"]="issue_known_with_launch_fallback"
            expanded.append(r)
    pooled=pool_scores(pd.DataFrame(expanded))
    pooled["aggregate_bias_pct"]=100*pooled.signed_error_sum/pooled.actual_units
    return covers,expanded,records(pooled)

def full_merch(df):
    # Same exact invoice signature rules but use entire worksheet, not only complete months.
    # This permits matching through the end of the last complete forecast week.
    m=df.copy()
    m["SKU"]=m.StockCode.astype(str).str.strip().str.upper()
    m=m.loc[m.SKU.str.fullmatch(r"[0-9]{5}[A-Z]*")].copy()
    m["invoice_key"]=m.Invoice.astype(str)
    sale=m.invoice_key.str.isnumeric()&(m.Quantity>0)&(m.Price>0)
    ret=m.invoice_key.str.startswith("C")&(m.Quantity<0)&(m.Price>0)
    m["direction"]=np.select([sale,ret],["sale","return"],default="other")
    return m

def corrected_experiment(df,weekly):
    sales=raw_weekly(df,weekly)
    merch=full_merch(df)
    cutoffs=[weekly.columns[32].start_time,weekly.columns[40].start_time,(weekly.columns[-1]+1).start_time]
    tr,hi,te=[adjusted_asof(merch,sales,weekly,c) for c in cutoffs]
    train=tr.iloc[:,:32];valid=hi.iloc[:,32:40];history=hi.iloc[:,:40];test=te.iloc[:,40:]
    same=(weekly.iloc[:,:32].sum(axis=1)>0)&(train.sum(axis=1)>0)
    r,c,p=evaluate_fold(train,valid,history,test,40,"adjusted_asof")
    a,_,_=evaluate_fold(weekly.loc[same].iloc[:,:32],weekly.loc[same].iloc[:,32:40],
        weekly.loc[same].iloc[:,:40],weekly.loc[same].iloc[:,40:],40,"reported_common")
    b,_,_=evaluate_fold(train.loc[same],valid.loc[same],history.loc[same],test.loc[same],40,"adjusted_common")
    return records(pd.DataFrame(r+a+b)),c,records(pd.DataFrame(p)),[str(x) for x in cutoffs]

def audit_summary(review,data):
    rates=review["narrative"]
    windows=[]
    for a,b in zip(review["years"][0]["windows"],review["years"][1]["windows"]):
        assert a["minutes"]==b["minutes"]
        windows.append({"minutes":a["minutes"],"first":a["value_return_rate"],"second":b["value_return_rate"],
                    "delta_pp":b["value_return_rate"]-a["value_return_rate"]})
    # Sensitivity to the largest uniquely matched pair in second period.
    audit=data["cancellation_audits"][1]
    stats=audit["stats"]
    pairs=audit["top_pairs"]
    largest=max(pairs,key=lambda x:x["value"]) if pairs else None
    if largest:
        v=largest["value"]
        adjusted=data["adjusted"][1]["summary"]
        rate=100*(adjusted["return_value"]+v)/(adjusted["gross_sales"]+v)
        largest={"sku":largest["skus"],"value":v,"share":100*v/stats["matched_value"],
                 "second_rate_without_excluding_pair":rate}
    return {"windows":windows,"largest":largest}

def update_html(source,target,review):
    html=source.read_text(encoding="utf-8")
    a="const DATA=";b=";\nlet year="
    i=html.index(a)+len(a);j=html.index(b,i)
    data=json.loads(html[i:j]);data["review"]=review
    html=html[:i]+json.dumps(data,ensure_ascii=False,separators=(",",":"),allow_nan=False).replace("<","\\u003c")+html[j:]
    replacements=[
      ("The reversal depends on the matching rule.","The direction changes with the window (15 min versus 30–120 min); one large pair dominates the adjustment."),
      ("<strong>AZ:</strong> monitor service risk and variability","<strong>High-value variability:</strong> use the narrower exploratory CV shortlist in Validation; nearly all A items are AZ"),
      ("Review for planning risk","Broad category; see Validation shortlist"),
      ("untouched 12-week test","original 12-week holdout (retrospectively explored)"),
      ("cold-start SKUs are not covered.","this includes products introduced during validation. See Validation for issue-date coverage and a launch fallback."),
      ("Try rolling-origin validation, seasonal features, demand outlier checks and cold-start rules before deployment.","The original holdout is not sufficient for choosing a model. See Validation for rolling-origin results, Median baseline, bias tradeoffs and issue-date coverage."),
      ("Cold-start coverage","Original training-cohort coverage"),
      ("Unknown at initial training","Absent in initial training (not necessarily unseen at issue date)"),
      ("Matching is restricted to the same complete-month window as the cancellation audit; forecast-week days outside it remain unchanged.","Forecast matching uses the entire worksheet truncated at each chronological cutoff, including the final complete forecast week. Financial matching remains on complete calendar months."),
      ("The reversal depends on the matching rule.","The direction depends on the window."),
      ("Reported return value rate rose, but after matching rapid full cancellations it fell.","Reported return value rate rose. The adjustment reverses the direction at 30–120 minutes, but not at 15 minutes; the trend is not robust.")
    ]
    for old,new in replacements:
        if old in html:html=html.replace(old,new,1)
    # Append new evidence to the Validation tab, and explicit foreground messages on legacy tabs.
    marker="function reviewPage(){"
    assert html.count(marker)==1
    html=html.replace(marker,FINAL_JS+"\n"+marker,1)
    marker="main.innerHTML=out;\n lineChart(\"reviewMAE\""
    assert html.count(marker)==1
    html=html.replace(marker,"out+=portfolioEvidence(r);\n "+marker,1)
    # Put rolling caveat above original forecast cards, not just at the bottom.
    marker=' const metrics=["MAE","RMSE","WAPE","Bias"]'
    assert html.count(marker)==1
    html=html.replace(marker,' out+=portfolioForecastNote();\n'+marker,1)
    target.write_text(html,encoding="utf-8")

FINAL_JS=r"""
function portfolioForecastNote(){
 const r=DATA.review.years[year],p=r.pooled.find(x=>x.model==="Median");
 return '<div class="callout" style="margin:0 0 16px"><strong>Rolling benchmark:</strong> Median pooled aggregate bias is '+pct(100*p.signed_error_sum/p.actual_units)+'. Select a metric with the business owner before using forecasts; the cards below describe the original holdout only. <button class="market-link" type="button" onclick="page=\'review\';render()">View validation</button></div>';
}
function portfolioEvidence(r){
 const x=DATA.review.portfolio, c=r.issue_coverage.at(-1), l=x.largest;
 let out=panel("Return-window robustness","Adjusted merchandise return value / adjusted gross sales",table(["Window (min)","2009–2010","2010–2011","Change (pp)"],x.windows.map(w=>[n(w.minutes),pct(w.first),pct(w.second),n(w.delta_pp,2)]))+
 '<p class="meta">Compare direction across all tested windows; in this audited dataset it is not robust. '+(l?'Largest second-year match: '+money(l.value,2)+' ('+pct(l.share)+' of 60-minute matched value). Keeping this pair alone would yield '+pct(l.second_rate_without_excluding_pair)+' for the second year.':'No matched pairs.')+'</p>');
 out+='<div class="layout equal">'+panel("Issue-date coverage","Validation-new SKUs receive a mean-since-first-observed-sales fallback; genuinely unseen SKUs still excluded.",table(["Origin","Validation-new units","Unseen units","Unseen share","Now covered"],r.issue_coverage.map(v=>[n(v.origin),n(v.validation_new_units),n(v.unseen_at_issue_units),pct(v.unseen_at_issue_share),pct(v.covered_share)])))+panel("Expanded cohort benchmark","Same launch fallback for every model · 5 overlapping tests",table(["Model","MAE","RMSE","WAPE","Volume bias"],r.issue_pooled.map(m=>[esc(m.model),n(m.MAE,2),n(m.RMSE,2),pct(m.WAPE),pct(m.aggregate_bias_pct)])))+'</div>';
 out+='<div class="note"><strong>Decision priorities:</strong> investigate invoice 23166 and cancellation reason codes before assessing quality; investigate declining order and unit counts and UK concentration; prioritize the A-class CV shortlist with margin, stock, lead-time and supplier data. Do not select replenishment policy from MAE alone. Unseen products require launch/assortment information.</div>';
 return out;
}
"""

def readme(out,review):
    path=out/"README.md"
    write_readme(path,review)
    s=path.read_text()
    s=s.replace("python retail_extended.py","python build_dashboard.py\npython retail_extended.py",1)
    s=s.replace("python retail_validation.py\n","python retail_validation.py\npython retail_finalize.py\n",1)
    s=s.replace("The first dashboard snapshot `retail_dashboard.html` must accompany these scripts; it was built from the original CSV exports.","The base dashboard is regenerated from the CSVs and bundled template by build_dashboard.py.")
    s=s.replace("Open `retail_dashboard_reviewed.html` offline.","Open `retail_dashboard_portfolio.html` offline. To rebuild in one step run `python run_pipeline.py`.")
    s=s.replace("Install pandas, numpy and openpyxl in a virtual environment.","Use Python 3.14 and install the pinned dependencies with `python -m pip install -r requirements.txt`.")
    s+="\n## Final audit follow-up\n\n"
    s+="Return direction is not robust across the tested windows. The 15-minute window increases between years, while the 30, 60 and 120-minute windows decrease in the audited dataset.\n\n"
    s+="| Window | Year 1 | Year 2 | Change (pp) |\n|---:|---:|---:|---:|\n"
    for w in review["portfolio"]["windows"]:s+=f"| {w['minutes']} | {w['first']:.2f}% | {w['second']:.2f}% | {w['delta_pp']:+.2f} |\n"
    l=review["portfolio"]["largest"]
    if l:s+=f"\nLargest second-year exact pair (SKU {l['sku']}): £{l['value']:,.2f}, {l['share']:.2f}% of matched value. Retaining it gives a second-year adjusted rate of {l['second_rate_without_excluding_pair']:.2f}%. No physical defect is established.\n"
    s+="\n| Period | Validation-new units | Truly unseen units | Truly unseen share | Covered at issue |\n|---|---:|---:|---:|---:|\n"
    for y in review["years"]:
        c=y["issue_coverage"][-1]
        s+=f"| {y['sheet']} | {c['validation_new_units']:,.0f} | {c['unseen_at_issue_units']:,.0f} | {c['unseen_at_issue_share']:.2f}% | {c['covered_share']:.2f}% |\n"
    s+="\n| Period | Median pooled MAE | Median aggregate bias | SES pooled MAE | SES aggregate bias |\n|---|---:|---:|---:|---:|\n"
    for y in review["years"]:
        p={r["model"]:r for r in y["pooled"]}
        med, ses=p["Median"],p["SES"]
        s+=f"| {y['sheet']} | {med['MAE']:.2f} | {100*med['signed_error_sum']/med['actual_units']:.2f}% | {ses['MAE']:.2f} | {100*ses['signed_error_sum']/ses['actual_units']:.2f}% |\n"
    s+="\nThe lower Median MAE is accompanied by a large aggregate shortfall; the error cost must be chosen by the business.\n"
    s+="\nThe new fallback forecasts validation-new products using mean sales since their first observed sale, with no future data. The original benchmark remains separate; expanded benchmark covers products observed by forecast issue. Unseen products are still excluded. No inventory policy is established.\n"
    s+=("\nThe corrected adjusted-demand experiment matches within the full worksheet available as of each cutoff, including the complete final forecast week; financial sensitivity still uses complete months.\n" if review["portfolio"]["raw_corrected"] else "\n**Preliminary only:** corrected raw-data adjusted forecast was not run. Earlier inconsistent adjusted forecast has been removed.\n")
    s+="\n### Prioritized actions\n\n1. Review exact and ambiguous cancellation evidence against source-system reasons.\n2. Investigate order and unit decline and UK net-sales concentration; isolate price and assortment mix if transaction cost/product master are available.\n3. Review high-revenue/high-CV items using cost, lead time and availability.\n4. Define underprediction/overprediction costs and evaluate stock policies with stockout and launch data before deployment.\n\nOriginal transaction workbook is not redistributed. The dashboard is an aggregate descriptive snapshot; source data attribution: UCI Online Retail II.\n"
    path.write_text(s)

def main():
    p=ArgumentParser(description=__doc__);p.add_argument("--project",type=Path,default=ROOT);p.add_argument("--skip-raw",action="store_true");p.add_argument("--no-package",action="store_true")
    a=p.parse_args();root=a.project.resolve()
    out=root/"retail_portfolio_results";out.mkdir(exist_ok=True)
    source=root/"retail_dashboard_reviewed.html"
    dashboard=json.loads(source.read_text().split("const DATA=",1)[1].split(";\nlet year=",1)[0])
    review=copy.deepcopy(dashboard["review"])
    assert review==json.loads((root/"retail_validation_results/review_summary.json").read_text()),"Dashboard/CSV snapshot mismatch"
    review["portfolio"]=audit_summary(review,dashboard)
    review["portfolio"]["raw_corrected"]=not a.skip_raw
    book=None if a.skip_raw else pd.ExcelFile(root/"data/online_retail_II.xlsx")
    try:
        for i,y in enumerate(review["years"]):
            sheet=y["sheet"];folder=sheet.replace(" ","_");print("\nFINALIZING",sheet,flush=True)
            weekly=weekly_matrix(root/"retail_results"/folder/"weekly_demand.csv")
            c,e,pool=expanded_benchmark(weekly,y["rolling"])
            y.update(issue_coverage=c,issue_rolling=e,issue_pooled=pool)
            pd.DataFrame(c).to_csv(out/(folder+"_issue_coverage.csv"),index=False)
            pd.DataFrame(pool).to_csv(out/(folder+"_issue_benchmark.csv"),index=False)
            for cov,newcov in zip(y["coverage"],c):
                assert np.isclose(cov["excluded_test_units"],newcov["validation_new_units"]+newcov["unseen_at_issue_units"])
            if book is not None:
                print("Correcting adjusted forecast boundaries...",flush=True)
                rows,cov,params,cutoffs=corrected_experiment(load_sheet(book,sheet),weekly)
                y.update(adjusted_forecast=rows,adjusted_coverage=cov,adjusted_cutoffs=cutoffs)
                pd.DataFrame(rows).to_csv(out/(folder+"_adjusted_forecast.csv"),index=False)
                pd.DataFrame(params).to_csv(out/(folder+"_adjusted_parameters.csv"),index=False)
            else:
                for k in ("adjusted_forecast","adjusted_coverage"):y.pop(k,None)
            print("Issue-date coverage:",c[-1],flush=True)
    finally:
        if book is not None:book.close()
    # Existing review tab assumes adjusted forecasts whenever 'windows' exists.
    # For preliminary mode retain window evidence separately, suppress obsolete experiment.
    if a.skip_raw:
        for y in review["years"]:y.pop("windows",None)
    (out/"portfolio_summary.json").write_text(json.dumps(review,ensure_ascii=False,indent=2,allow_nan=False))
    update_html(source,root/"retail_dashboard_portfolio.html",review)
    readme(out,review)
    print("\nPORTFOLIO FINALIZATION COMPLETE" if not a.skip_raw else "\nPRELIMINARY PORTFOLIO — RAW CHECK STILL REQUIRED")
    print("Dashboard:",root/"retail_dashboard_portfolio.html")
    print("README:",out/"README.md")
    if not a.skip_raw and not a.no_package:make_repo(root,out)

def make_repo(root,out):
    repo=root/"retail_intelligence_portfolio"
    if repo.exists():raise FileExistsError(f"Existing repository preserved: {repo}. Rename it before creating another.")
    required=["retail_analysis_refactored.py","retail_extended.py","retail_cancellations.py","retail_dashboard_polish.py","retail_validation.py","retail_finalize.py","build_dashboard.py","dashboard_template.html","run_pipeline.py","requirements.txt","test_portfolio.py",".gitignore"]
    for name in required:
        if not (root/name).is_file():raise FileNotFoundError(root/name)
    repo.mkdir()
    for name in required:shutil.copy2(root/name,repo/name)
    shutil.copy2(out/"README.md",repo/"README.md")
    (repo/"data").mkdir();(repo/"data/README.md").write_text("Download Online Retail II from UCI and put the workbook here as online_retail_II.xlsx. Do not commit the workbook.\n")
    shutil.copy2(root/"retail_dashboard_portfolio.html",repo/"retail_dashboard_portfolio.html")
    summary=repo/"portfolio_evidence";summary.mkdir()
    for p in out.glob("*.csv"):shutil.copy2(p,summary/p.name)
    shutil.copy2(out/"portfolio_summary.json",summary/"portfolio_summary.json")
    print("GitHub-ready local directory:",repo)

if __name__=="__main__":main()
