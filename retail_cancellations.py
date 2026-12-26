"""Conservative rapid full-merchandise-cancellation sensitivity analysis.

Run in the existing project folder: python retail_cancellations.py
Creates retail_cancellation_results/ and retail_dashboard_final.html.
Original data, prior reports and dashboards are never modified.
"""
from argparse import ArgumentParser
from bisect import bisect_left
from collections import defaultdict, Counter
from pathlib import Path
import json
import numpy as np
import pandas as pd
from retail_analysis_refactored import load_sheet, complete_periods, SHEETS
from retail_extended import aggregate, records

ROOT = Path(__file__).resolve().parent
PAIR_COLUMNS = ["sale_invoice", "return_invoice", "sale_date", "return_date", "minutes",
                "country", "sku_count", "merchandise_lines", "units", "value", "skus"]

def prepare(df):
    """Same full-month and merchandise operation rules used by earlier analysis."""
    months = complete_periods(df.InvoiceDate, "M")
    if len(months) != 12:
        raise ValueError(f"Expected 12 complete months; found {len(months)}")
    df = df.loc[df.InvoiceDate.dt.to_period("M").isin(months)].copy()
    df["SKU"] = df.StockCode.astype(str).str.strip().str.upper()
    merch = df.loc[df.SKU.str.fullmatch(r"[0-9]{5}[A-Z]*")].copy()
    merch["invoice_key"] = merch.Invoice.astype(str)
    sale = merch.invoice_key.str.isnumeric() & (merch.Quantity > 0) & (merch.Price > 0)
    ret = merch.invoice_key.str.startswith("C") & (merch.Quantity < 0) & (merch.Price > 0)
    merch["direction"] = np.select([sale,ret], ["sale","return"], default="other")
    d = merch.loc[sale | ret].copy()
    d["Month"] = d.InvoiceDate.dt.strftime("%Y-%m")
    d["Country"] = d.Country.fillna("Unspecified (missing)").astype(str)
    is_sale = d.direction.eq("sale")
    d["sale_units"] = d.Quantity.where(is_sale,0)
    d["return_units"] = -d.Quantity.where(~is_sale,0)
    d["sale_value"] = d.sale_units*d.Price
    d["return_value"] = d.return_units*d.Price
    d["sale_invoice"] = d.Invoice.where(is_sale)
    d["return_invoice"] = d.Invoice.where(~is_sale)
    return merch, d, months

def find_pairs(merch, minutes=60):
    """Bipartite exact matching. Only mutually unique, strictly ordered edges survive.

    Unit of matching = complete merchandise invoice multiset (SKU, abs qty, unit price).
    Repeated identical rows retain their multiplicity. Non-merchandise is not matched.
    Require all merchandise lines to be valid on each invoice, one timestamp,
    one country, one known customer (no missing values). Never infer customer IDs.
    Candidate graph contains every eligible sale strictly earlier than the return,
    at most 'minutes' apart. A sale and return must each have degree exactly one.
    """
    g=merch.groupby("invoice_key",sort=False,dropna=False)
    meta=g.agg(n=("invoice_key","size"),kind=("direction","first"),
        kinds=("direction","nunique"),customer=("Customer ID","first"),
        customer_n=("Customer ID","nunique"),customer_present=("Customer ID","count"),
        country=("Country","first"),country_n=("Country","nunique"),
        country_present=("Country","count"),date=("InvoiceDate","first"),
        dates=("InvoiceDate","nunique"),date_present=("InvoiceDate","count"))
    eligible=meta.kinds.eq(1)&meta.kind.isin(["sale","return"])&meta.customer_n.eq(1)&meta.customer_present.eq(meta.n)&meta.country_n.eq(1)&meta.country_present.eq(meta.n)&meta.dates.eq(1)&meta.date_present.eq(meta.n)
    valid=meta.loc[eligible]
    lines=merch.loc[merch.invoice_key.isin(valid.index),["invoice_key","SKU","Quantity","Price"]].copy()
    lines["Quantity"]=lines.Quantity.abs()
    lines=lines.sort_values(["invoice_key","SKU","Quantity","Price"],kind="stable")
    # Tuple of exact line triples, preserving multiplicity and avoiding rounding-based matches.
    signatures=defaultdict(list)
    for inv,sku,qty,price in lines.itertuples(index=False,name=None):
        signatures[inv].append((str(sku),float(qty),float(price)))
    sales=defaultdict(list)
    returns=[]
    for inv,row in valid.iterrows():
        sig=tuple(signatures[inv])
        key=(row.customer,str(row.country),sig)
        record=(pd.Timestamp(row.date),str(inv),key)
        if row.kind=="sale": sales[key].append(record[:2])
        else: returns.append(record)
    for group in sales.values():group.sort()
    sale_times={key:[x[0] for x in group] for key,group in sales.items()}
    candidates={}
    sale_degree=Counter()
    delta=pd.Timedelta(minutes=minutes)
    for rdate,rid,key in returns:
        group=sales.get(key,[])
        time=sale_times.get(key,[])
        lo=bisect_left(time,rdate-delta)
        hi=bisect_left(time,rdate) # strict earlier, not a simultaneous-timestamp guess
        found=group[lo:hi]
        if found:
            candidates[rid]=found
            sale_degree.update(sid for _,sid in found)
    pairs=[]
    for rdate,rid,key in returns:
        options=candidates.get(rid,[])
        if len(options)!=1:continue
        sdate,sid=options[0]
        if sale_degree[sid]!=1:continue
        sig=key[2]
        sku_set=sorted({x[0] for x in sig})
        pairs.append({"sale_invoice":sid,"return_invoice":rid,"sale_date":sdate,"return_date":rdate,
          "minutes":(rdate-sdate).total_seconds()/60,"country":key[1],
          "sku_count":len(sku_set),"merchandise_lines":len(sig),"units":sum(x[1] for x in sig),
          "value":sum(x[1]*x[2] for x in sig),"skus":";".join(sku_set)})
    result=pd.DataFrame(pairs,columns=PAIR_COLUMNS).sort_values("value",ascending=False)
    assert result.sale_invoice.is_unique and result.return_invoice.is_unique
    stats={"eligible_sale_invoices":int((valid.kind=="sale").sum()),
           "eligible_return_invoices":int((valid.kind=="return").sum()),
           "merchandise_invoices_total":len(meta),"ineligible_invoices":int((~eligible).sum()),
           "return_invoices_with_candidates":len(candidates),
           "ambiguous_return_invoices":sum(len(v)!=1 or sale_degree[v[0][1]]!=1 for v in candidates.values()),
           "candidate_edges":sum(len(v) for v in candidates.values()),"matched_pairs":len(result),
           "matched_value":float(result.value.sum()),"matched_units":float(result.units.sum()),
           "window_minutes":minutes}
    return result,stats

def summarize(data, sheet, months):
    sale_val=float(data.sale_value.sum());ret_val=float(data.return_value.sum())
    su=int(data.sale_units.sum());ru=int(data.return_units.sum())
    sku_count=data.groupby("SKU")[["sale_units","return_units"]].sum()
    return {"sheet":sheet,"start":str(months.min()),"end":str(months.max()),"gross_sales":sale_val,
        "net_sales":sale_val-ret_val,"return_value":ret_val,"units_sold":su,"returned_units":ru,
        "orders":int(data.sale_invoice.nunique()),"return_invoices":int(data.return_invoice.nunique()),
        "countries":int(data.Country.nunique()),"sold_skus":int(sku_count.sale_units.gt(0).sum()),
        "returned_skus":int(sku_count.return_units.gt(0).sum()),
        "return_only_skus":int((sku_count.sale_units.eq(0)&sku_count.return_units.gt(0)).sum()),
        "unit_return_rate":100*ru/su if su else None,"value_return_rate":100*ret_val/sale_val if sale_val else None}

def adjusted_aggregates(data, summary, target):
    products=aggregate(data,["SKU"],True).sort_values("gross_sales",ascending=False)
    products["Category"]="N/A"
    positive=products.gross_sales.gt(0)
    if positive.any():
        share=products.loc[positive,"gross_sales"]/products.gross_sales.sum()
        previous=share.cumsum().shift(1,fill_value=0)
        products.loc[positive,"Category"]=np.select([previous<.8,previous<.95],["A","B"],default="C")
    country=aggregate(data,["Country"]).sort_values("net_sales",ascending=False)
    country_month=aggregate(data,["Country","Month"])
    country_sku=aggregate(data,["Country","SKU"]).merge(products[["SKU","description","Category"]],on="SKU",how="left",validate="many_to_one")
    total_month=aggregate(data,["Month"])
    for table in (products,country,country_month,country_sku,total_month):
        for metric in ("gross_sales","net_sales","return_value","units_sold","returned_units"):
            assert np.isclose(table[metric].sum(),summary[metric],atol=.02,rtol=0), f"Adjusted aggregation {metric} mismatch"
    for name,table in (("products",products),("countries",country),("country_month",country_month),("country_products",country_sku),("total_month",total_month)):
        table.to_csv(target/f"adjusted_{name}.csv",index=False)
    return {"summary":summary,"products":records(products),"countries":records(country),
            "country_month":records(country_month),"country_products":records(country_sku),"total_month":records(total_month)}

def analyze(df, sheet, target, original, minutes):
    merch,data,months=prepare(df)
    before=summarize(data,sheet,months)
    for k in ("gross_sales","return_value","net_sales","units_sold","returned_units"):
        if not np.isclose(before[k],original["summary"][k],atol=.02,rtol=0):
            raise ValueError("Extended dashboard snapshot does not match workbook: "+k)
    pairs,stats=find_pairs(merch,minutes)
    excluded=set(pairs.sale_invoice)|set(pairs.return_invoice)
    adjusted=data.loc[~data.invoice_key.isin(excluded)].copy()
    after=summarize(adjusted,sheet,months)
    assert np.isclose(before["gross_sales"]-after["gross_sales"],stats["matched_value"],rtol=0,atol=.02)
    assert np.isclose(before["return_value"]-after["return_value"],stats["matched_value"],rtol=0,atol=.02)
    assert before["units_sold"]-after["units_sold"]==stats["matched_units"]
    assert before["returned_units"]-after["returned_units"]==stats["matched_units"]
    assert np.isclose(before["net_sales"],after["net_sales"],rtol=0,atol=.02)
    target.mkdir(parents=True,exist_ok=True)
    pairs.to_csv(target/"matched_invoice_pairs.csv",index=False)
    pd.DataFrame([stats]).to_csv(target/"matching_audit.csv",index=False)
    pd.DataFrame([{"scenario":"reported",**before},{"scenario":"adjusted",**after}]).to_csv(target/"scenario_comparison.csv",index=False)
    original["total_month"]=records(aggregate(data,["Month"]))
    adjusted_data=adjusted_aggregates(adjusted,after,target)
    top=pairs.head(20).drop(columns=["sale_invoice","return_invoice"]).copy()
    # Dashboard is aggregate / de-identified: only pair amounts, times, market and SKU codes.
    top["sale_date"]=top.sale_date.astype(str)
    top["return_date"]=top.return_date.astype(str)
    # Consistent summary for the anchor case even if it is not among top 20 by value.
    focus="23166"
    def focus_record(frame):
        row=frame.loc[frame.SKU.eq(focus)]
        if row.empty:return None
        a=aggregate(row,["SKU"],True)
        return records(a)[0]
    audit={"stats":stats,"top_pairs":records(top),"focus_before":focus_record(data),"focus_after":focus_record(adjusted)}
    print(f"\n{sheet} — rapid full merchandise cancellation audit ({minutes} min)",flush=True)
    print(f"Mutually unique matched pairs: {stats['matched_pairs']:,}; ambiguous retained: {stats['ambiguous_return_invoices']:,}")
    print(f"Excluded matched sale and return value each: £{stats['matched_value']:,.2f}")
    print(pd.DataFrame([{"Scenario":"Reported",**before},{"Scenario":"Adjusted",**after}])[["Scenario","gross_sales","return_value","net_sales","unit_return_rate","value_return_rate"]].round(4).to_string(index=False))
    if not pairs.empty:
        print("\nTOP 5 MATCHED CANCELLATIONS")
        print(pairs.head(5)[["sale_invoice","return_invoice","minutes","units","value","skus"]].round(2).to_string(index=False))
    print("Net sales invariant and aggregation reconciliations: PASSED")
    return adjusted_data,audit

def load_dashboard(path):
    html=path.read_text(encoding="utf-8")
    a="const DATA=";b=";\nlet year="
    if html.count(a)!=1 or html.count(b)!=1:raise ValueError("Unexpected dashboard version")
    start=html.index(a)+len(a);end=html.index(b,start)
    d=json.loads(html[start:end])
    if len(d.get("extended",[]))!=2:raise ValueError("Use retail_dashboard_extended.html, not the original dashboard")
    return html,start,end,d

def write_dashboard(html,start,end,data,dest):
    raw=json.dumps(data,ensure_ascii=False,separators=(",",":"),allow_nan=False).replace("<","\\u003c")
    html=html[:start]+raw+html[end:]
    replacements=[
        ('<button data-page="returns" aria-selected="false">Returns &amp; risk</button>', '<button data-page="returns" aria-selected="false">Returns &amp; risk</button><button data-page="cancelAudit" aria-selected="false">Cancellation audit</button>'),
        ('<label for="year">Analysis period</label>', '<span id="scenarioWrap" style="display:none;align-items:center;gap:8px"><label for="scenario">Scenario</label><select id="scenario"><option value="reported">Reported</option><option value="adjusted">Adjusted</option></select></span><label for="year">Analysis period</label>'),
        ('const EX=()=>DATA.extended[year];','let scenario="reported";const exYears=()=>scenario==="adjusted"?DATA.adjusted:DATA.extended;const EX=()=>exYears()[year];'),
        ('const exYears=()=>DATA.extended;',''),
        ('prior=new Map(DATA.extended[0].countries.map','prior=new Map(exYears()[0].countries.map'),
        ('previous=exMarketData(DATA.extended[0],market)','previous=exMarketData(exYears()[0],market)'),
        ('return DATA.years[i].monthly.find(x=>x.Month===month)?.orders??0','return d.total_month.find(x=>x.Month===month)?.orders??0'),
        ('({overview,products,forecast,quality,method,geo,leaders,returns}[page])();','({overview,products,forecast,quality,method,geo,leaders,returns,cancelAudit}[page])();updateScenarioUI();'),
        ('function render(){',AUDIT_JS+'\nfunction render(){'),
        ('<h2>Business interpretation</h2>','<h2>Rapid full merchandise cancellation sensitivity</h2><p>Exact merchandise invoice multiset, one known customer, country and timestamp, strict subsequent cancellation within the configured window. Both sale and return must have a single candidate; ambiguous, unmatched and boundary-spanning cases remain reported. The adjusted view excludes both matched merchandise sides while retaining identical net sales. It is not audited revenue, a claim of product defects, or a full invoice reconciliation of non-merchandise. Forecasting, original Overview, ABC/XYZ and Data Quality remain reported-only and are not refitted.</p><h2>Business interpretation</h2>')]
    for a,b in replacements:
        if html.count(a)!=1:raise ValueError(f"Unexpected dashboard version: missing or duplicate marker {a[:60]}")
        html=html.replace(a,b,1)
    html=html.replace("</style>", "@media(max-width:850px){.period{flex-wrap:wrap;justify-content:flex-end}.period label{white-space:nowrap}}"+ "</style>",1)
    html=html.replace("<title>Retail intelligence — Extended | Online Retail II</title>","<title>Retail intelligence — Cancellation audit | Online Retail II</title>",1)
    dest.parent.mkdir(parents=True,exist_ok=True)
    dest.write_text(html,encoding="utf-8")

def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--input",type=Path,default=ROOT/"data"/"online_retail_II.xlsx")
    parser.add_argument("--dashboard",type=Path,default=ROOT/"retail_dashboard_extended.html")
    parser.add_argument("--output",type=Path,default=ROOT/"retail_cancellation_results")
    parser.add_argument("--html",type=Path,default=ROOT/"retail_dashboard_final.html")
    parser.add_argument("--minutes",type=int,default=60,help="Candidate window in minutes (1–1440); default 60")
    args=parser.parse_args()
    if not 1<=args.minutes<=1440:raise ValueError("--minutes must be 1–1440")
    if args.html.resolve()==args.dashboard.resolve():raise ValueError("Output must not overwrite original dashboard")
    html,start,end,data=load_dashboard(args.dashboard)
    adjusted=[];audits=[]
    with pd.ExcelFile(args.input) as book:
        for index,sheet in enumerate(SHEETS):
            print(f"Reading {sheet}…",flush=True)
            a,b=analyze(load_sheet(book,sheet),sheet,args.output/sheet.replace(" ","_"),data["extended"][index],args.minutes)
            adjusted.append(a);audits.append(b)
    data["adjusted"]=adjusted;data["cancellation_audits"]=audits
    summary=pd.DataFrame([{"sheet":SHEETS[i],**x["stats"]} for i,x in enumerate(audits)])
    summary.to_csv(args.output/"matching_summary.csv",index=False)
    write_dashboard(html,start,end,data,args.html)
    print("\nCANCELLATION ANALYSIS COMPLETE")
    print(summary[["sheet","matched_pairs","ambiguous_return_invoices","matched_value","matched_units"]].round(2).to_string(index=False))
    print(f"Results: {args.output.resolve()}\nDashboard: {args.html.resolve()}")


AUDIT_JS = r"""function updateScenarioUI(){
 const active=["geo","leaders","returns","cancelAudit"].includes(page);
 const wrap=document.getElementById("scenarioWrap");
 wrap.style.display=active?"flex":"none";
 document.getElementById("scenario").value=scenario;
 document.getElementById("scenario").onchange=e=>{scenario=e.target.value;const countries=exCountries();if(geoMarket&&!countries.includes(geoMarket))geoMarket="";if(leaderMarket&&!countries.includes(leaderMarket))leaderMarket="";if(returnMarket&&!countries.includes(returnMarket))returnMarket="";render()};
 if(active&&page!=="cancelAudit"){
  const scope=main.querySelector(".scope");
  if(scope)scope.insertAdjacentHTML("beforeend","<br><strong>"+(scenario==="adjusted"?"Adjusted · matched cancellations excluded":"Reported · original merchandise transactions")+"</strong>");
 }else if(!active&&page!=="method"){
  const scope=main.querySelector(".scope");
  if(scope)scope.insertAdjacentHTML("beforeend","<br><strong>Reported data only</strong>");
 }
}
function cancelAudit(){
 const before=DATA.extended[year].summary,after=DATA.adjusted[year].summary,audit=DATA.cancellation_audits[year],s=audit.stats,active=EX().summary;
 let out=title("Rapid cancellation audit","Matched full merchandise invoices · conservative analytical sensitivity.",exScope()+"<br><strong>"+(scenario==="adjusted"?"Adjusted scenario":"Reported scenario")+"</strong>");
 out+='<div class="kpis">'+kpi("Gross product sales",short(active.gross_sales),scenario==="adjusted"?"Matched sale value excluded":"Reported merchandise sales")+kpi("Return value",short(active.return_value),scenario==="adjusted"?"Matched return value excluded":"Reported merchandise returns")+kpi("Value return rate",pct(active.value_return_rate),"Return value / gross sales")+kpi("Net product sales",short(active.net_sales),"Invariant to matched pairs")+'</div>';
 out+='<div class="layout equal">'+panel("Reported vs adjusted","Compare both scenarios · same 12 months",table(["Metric","Reported","Adjusted"],[["Gross sales",money(before.gross_sales,2),money(after.gross_sales,2)],["Return value",money(before.return_value,2),money(after.return_value,2)],["Net sales",money(before.net_sales,2),money(after.net_sales,2)],["Units sold",n(before.units_sold),n(after.units_sold)],["Returned units",n(before.returned_units),n(after.returned_units)],["Unit return rate",pct(before.unit_return_rate),pct(after.unit_return_rate)],["Value return rate",pct(before.value_return_rate),pct(after.value_return_rate)]]))+panel("Matching controls","Exact full merchandise invoice fingerprint",'<div class="qualitylist">'+[["Window (minutes)",n(s.window_minutes)],["Eligible sale invoices",n(s.eligible_sale_invoices)],["Eligible return invoices",n(s.eligible_return_invoices)],["Return invoices with candidate",n(s.return_invoices_with_candidates)],["Mutually unique matched pairs",n(s.matched_pairs)],["Ambiguous return invoices retained",n(s.ambiguous_return_invoices)],["Matched value per side",money(s.matched_value,2)],["Matched units per side",n(s.matched_units)]].map(x=>'<div class="qualityitem"><span>'+x[0]+'</span><strong>'+x[1]+'</strong></div>').join("")+'</div>')+'</div>';
 let f=audit.focus_before,g=audit.focus_after;
 if(f){
 out+=panel("Case study · SKU 23166",esc(f.description||"Medium Ceramic Top Storage Jar")+" · matched invoice scenario",table(["Metric","Reported","Adjusted"],[["Units sold",n(f.units_sold),n(g?.units_sold??0)],["Returned units",n(f.returned_units),n(g?.returned_units??0)],["Return value",money(f.return_value,2),money(g?.return_value??0,2)],["Unit return rate",pct(f.unit_return_rate),pct(g?.unit_return_rate)],["Value return rate",pct(f.value_return_rate),pct(g?.value_return_rate)]])+'<p class="meta">Reported cancellation and matched-sale flows are examined separately; matching is not evidence about physical returns, defects, or customer sentiment.</p>')+'<div style="height:16px"></div>';
 }
 out+=panel("Largest matched cancellations",n(s.matched_pairs)+" mutually unique pairs · top 20 by merchandise value",audit.top_pairs.length?table(["Sale timestamp","Cancellation timestamp","Minutes","Country","SKU(s)","Units","Value"],audit.top_pairs.map(x=>[esc(x.sale_date),esc(x.return_date),n(x.minutes,1),esc(x.country),'<span style="display:inline-block;max-width:180px;white-space:normal">'+esc(x.skus)+'</span>',n(x.units),money(x.value,2)])):"<p>No unambiguous full merchandise pairs met this window.</p>");
 out+='<div class="note"><strong>Scope:</strong> Strictly later cancellation within '+n(s.window_minutes)+' minutes; same identified customer, country and exact full merchandise line multiset (including repeats). Both sides require exactly one candidate. Partial, unmatched, missing-ID, ambiguous and cross-boundary cases remain in reported transactions. Non-merchandise is outside this matching scope; results are not audited accounting adjustments. The adjusted scenario applies to Geography, Product performance and Returns. Forecasting, original Overview, ABC/XYZ and Data Quality are unchanged.</div>';
 main.innerHTML=out;
}
"""

if __name__ == "__main__":
    main()
