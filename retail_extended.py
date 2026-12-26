"""Extend the Online Retail II project with geographic, product and return analysis.

Run in the existing project folder: python retail_extended.py
Requires retail_analysis_refactored.py, retail_dashboard.html, and the original
workbook. Creates retail_dashboard_extended.html and retail_extended_results/.
The original dashboard and existing results are not changed.
"""
from argparse import ArgumentParser
from pathlib import Path
import json
import numpy as np
import pandas as pd

from retail_analysis_refactored import load_sheet, complete_periods, SHEETS

ROOT = Path(__file__).resolve().parent

def records(frame):
    return json.loads(frame.to_json(orient="records", double_precision=10))

def aggregate(data, keys, description=False):
    """Count invoices at the exact requested grain; return quantities as positive."""
    fields = {
        "gross_sales": ("sale_value", "sum"),
        "units_sold": ("sale_units", "sum"),
        "orders": ("sale_invoice", "nunique"),
        "return_value": ("return_value", "sum"),
        "returned_units": ("return_units", "sum"),
        "return_invoices": ("return_invoice", "nunique"),
    }
    if description:
        fields["description"] = ("Description", "first")
    result = data.groupby(keys, dropna=False).agg(**fields).reset_index()
    result["net_sales"] = result.gross_sales - result.return_value
    result["unit_return_rate"] = result.returned_units / result.units_sold.replace(0, np.nan) * 100
    result["value_return_rate"] = result.return_value / result.gross_sales.replace(0, np.nan) * 100
    result["aov"] = result.gross_sales / result.orders.replace(0, np.nan)
    return result

def analyze(df, sheet, target, old_summary):
    """Match the original merchandise rules, but restrict all new views to full months."""
    months = complete_periods(df.InvoiceDate, "M")
    if len(months) != 12:
        raise ValueError(f"{sheet}: expected 12 complete months, found {len(months)}")
    df = df.loc[df.InvoiceDate.dt.to_period("M").isin(months)].copy()
    inv = df.Invoice.astype(str)
    code = df.StockCode.astype(str).str.strip().str.upper()
    product = code.str.fullmatch(r"[0-9]{5}[A-Z]*")
    sale = product & inv.str.isnumeric() & (df.Quantity > 0) & (df.Price > 0)
    ret = product & inv.str.startswith("C") & (df.Quantity < 0) & (df.Price > 0)
    data = df.loc[sale | ret, ["Invoice", "Description", "Quantity", "Price", "Country", "InvoiceDate"]].copy()
    data["SKU"] = code.loc[data.index]
    data["Country"] = data.Country.fillna("Unspecified (missing)").astype(str)
    data["Month"] = data.InvoiceDate.dt.strftime("%Y-%m")
    is_sale = sale.loc[data.index]
    data["sale_units"] = data.Quantity.where(is_sale, 0)
    data["return_units"] = -data.Quantity.where(~is_sale, 0)
    data["sale_value"] = data.sale_units * data.Price
    data["return_value"] = data.return_units * data.Price
    data["sale_invoice"] = data.Invoice.where(is_sale)
    data["return_invoice"] = data.Invoice.where(~is_sale)
    products = aggregate(data, ["SKU"], True).sort_values("gross_sales", ascending=False)
    products["Category"] = "N/A"
    positive = products.gross_sales > 0
    share = products.loc[positive, "gross_sales"] / products.gross_sales.sum()
    previous = share.cumsum().shift(1, fill_value=0)
    products.loc[positive, "Category"] = np.select([previous < .8, previous < .95], ["A", "B"], default="C")
    country = aggregate(data, ["Country"]).sort_values("net_sales", ascending=False)
    country_month = aggregate(data, ["Country", "Month"])
    country_sku = aggregate(data, ["Country", "SKU"])
    country_sku = country_sku.merge(products[["SKU", "description", "Category"]], on="SKU", how="left", validate="many_to_one")
    summary = {
        "sheet": sheet, "start": str(months.min()), "end": str(months.max()),
        "gross_sales": float(products.gross_sales.sum()), "net_sales": float(products.net_sales.sum()),
        "return_value": float(products.return_value.sum()), "units_sold": int(products.units_sold.sum()),
        "returned_units": int(products.returned_units.sum()),
        "orders": int(data.sale_invoice.nunique()), "return_invoices": int(data.return_invoice.nunique()),
        "countries": int(len(country)), "sold_skus": int(positive.sum()),
        "returned_skus": int((products.returned_units > 0).sum()),
        "return_only_skus": int(((products.units_sold == 0) & (products.returned_units > 0)).sum()),
        "unit_return_rate": float(products.returned_units.sum() / products.units_sold.sum() * 100),
        "value_return_rate": float(products.return_value.sum() / products.gross_sales.sum() * 100),
    }
    # Reconcile to the existing complete-month summary and between aggregation levels.
    assert np.isclose(summary["gross_sales"], old_summary["full_month_gross_sales"], rtol=0, atol=.02), "Gross-sales reconciliation failed"
    assert np.isclose(summary["net_sales"], old_summary["full_month_net_sales"], rtol=0, atol=.02), "Net-sales reconciliation failed"
    for table in (country, country_month, country_sku):
        for metric in ("gross_sales", "net_sales", "return_value", "units_sold", "returned_units"):
            assert np.isclose(table[metric].sum(), summary[metric], rtol=0, atol=.02), f"{metric}: aggregation reconciliation failed"
    target.mkdir(parents=True, exist_ok=True)
    for name, table in [("products", products), ("countries", country), ("country_month", country_month), ("country_products", country_sku)]:
        table.to_csv(target / f"{name}.csv", index=False)
    # Short audit outputs for review on a separate machine.
    products.loc[products.returned_units > 0].nlargest(20, "return_value").to_csv(target / "top_returns_value.csv", index=False)
    products.loc[(products.units_sold >= 100) & (products.orders >= 5) & (products.returned_units > 0)].nlargest(20, "unit_return_rate").to_csv(target / "top_returns_rate.csv", index=False)
    country.head(15).to_csv(target / "top_countries.csv", index=False)
    products.loc[positive].head(20).to_csv(target / "top_products_revenue.csv", index=False)
    print(f"\n{sheet} — complete months: {months.min()} to {months.max()}")
    print(f"Gross merchandise sales: £{summary['gross_sales']:,.2f}")
    print(f"Return value: £{summary['return_value']:,.2f} ({summary['value_return_rate']:.2f}%)")
    print(f"Units sold: {summary['units_sold']:,}; returned: {summary['returned_units']:,} ({summary['unit_return_rate']:.2f}%)")
    print(f"Countries: {summary['countries']}; sold SKUs: {summary['sold_skus']}; return-only SKUs: {summary['return_only_skus']}")
    print("Reconciliation with previous results: PASSED")
    print("\nTOP 5 RETURNED PRODUCTS BY VALUE:")
    print(products.loc[products.returned_units > 0].nlargest(5, "return_value")[["SKU","description","units_sold","returned_units","return_value","value_return_rate"]].round(2).to_string(index=False))
    return {"summary": summary, "products": records(products), "countries": records(country),
            "country_month": records(country_month), "country_products": records(country_sku)}

def extend_dashboard(source, dest, results):
    html = source.read_text(encoding="utf-8")
    # Read the snapshot from the original dashboard created for this project.
    start_marker = "const DATA="
    end_marker = ";\nlet year="
    if html.count(start_marker) != 1 or html.count(end_marker) != 1:
        raise ValueError("This is not the expected original retail_dashboard.html.")
    start = html.index(start_marker)+len(start_marker)
    end = html.index(end_marker,start)
    base = json.loads(html[start:end])
    for i, y in enumerate(base["years"]):
        expected = results[i]["summary"]
        if y["label"] != expected["sheet"].replace("Year ","") or not np.isclose(y["s"]["full_month_gross_sales"],expected["gross_sales"],rtol=0,atol=.02):
            raise ValueError("Dashboard snapshot does not match the workbook.")
    base["extended"] = results
    raw = json.dumps(base, ensure_ascii=False, separators=(",",":"), allow_nan=False).replace("<","\\u003c")
    html = html[:start] + raw + html[end:]
    anchor = '<button data-page="forecast" aria-selected="false">Forecasting</button>'
    added = '<button data-page="geo" aria-selected="false">Geography</button><button data-page="leaders" aria-selected="false">Product performance</button><button data-page="returns" aria-selected="false">Returns &amp; risk</button>'
    dispatcher = "({overview,products,forecast,quality,method}[page])();"
    if anchor not in html or dispatcher not in html or html.count("function render(){") != 1:
        raise ValueError("Unexpected dashboard version; original left unchanged.")
    html=html.replace(anchor,added+anchor,1).replace(dispatcher,"({overview,products,forecast,quality,method,geo,leaders,returns}[page])();",1)
    html=html.replace("function render(){", EXTENSION_JS + "\nfunction render(){",1)
    html=html.replace("<title>Retail intelligence | Online Retail II</title>","<title>Retail intelligence — Extended | Online Retail II</title>",1)
    html=html.replace("<h2>Business interpretation</h2>","<h2>Extended product and country analysis</h2><p>Geography, Product performance and Returns use the same non-overlapping 12-month windows. ABC is recalculated from those 12 months. Return amounts are classified cancellation/return lines, not matched to original sales; rates compare flows within the period, and can exceed 100%. Rates on a zero denominator are unknown. Minimum sales and order thresholds are adjustable; extreme cancellations should be investigated, not treated directly as product defects.</p><h2>Business interpretation</h2>",1)
    dest.parent.mkdir(parents=True,exist_ok=True)
    dest.write_text(html,encoding="utf-8")

def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--input",type=Path,default=ROOT/"data"/"online_retail_II.xlsx")
    parser.add_argument("--results",type=Path,default=ROOT/"retail_results")
    parser.add_argument("--dashboard",type=Path,default=ROOT/"retail_dashboard.html")
    parser.add_argument("--output",type=Path,default=ROOT/"retail_extended_results")
    parser.add_argument("--html",type=Path,default=ROOT/"retail_dashboard_extended.html")
    args=parser.parse_args()
    if args.html.resolve()==args.dashboard.resolve():
        raise ValueError("Choose a different output HTML to retain the original.")
    old=pd.read_csv(args.results/"year_summary.csv").set_index("sheet")
    results=[]
    with pd.ExcelFile(args.input) as book:
        for sheet in SHEETS:
            print(f"\nReading {sheet}…",flush=True)
            results.append(analyze(load_sheet(book,sheet),sheet,args.output/sheet.replace(" ","_"),old.loc[sheet]))
    pd.DataFrame([x["summary"] for x in results]).to_csv(args.output/"extended_summary.csv",index=False)
    extend_dashboard(args.dashboard,args.html,results)
    print("\nEXTENDED ANALYSIS COMPLETE")
    print(pd.DataFrame([x["summary"] for x in results])[["sheet","gross_sales","return_value","value_return_rate","units_sold","returned_units","unit_return_rate","countries"]].round(2).to_string(index=False))
    print(f"Results: {args.output.resolve()}\nDashboard: {args.html.resolve()}")


EXTENSION_JS = r"""let geoMarket="",geoMetric="net_sales",leaderMarket="",leaderMetric="gross_sales",leaderABC="",returnMarket="",returnMetric="return_value",returnABC="",minimumUnits=100,minimumOrders=5,leaderSearch="",returnSearch="";
const EX=()=>DATA.extended[year];
const exYears=()=>DATA.extended;
const exCountries=()=>[...new Set(exYears().flatMap(d=>d.countries.map(x=>x.Country)))].sort();
const countrySelect=(id,selected)=>'<select aria-label="Country" id="'+id+'"><option value="">All countries</option>'+exCountries().map(c=>'<option value="'+esc(c)+'" '+(c===selected?"selected":"")+'>'+esc(c)+'</option>').join("")+'</select>';
const optionSelect=(id,values,selected,label)=>'<select id="'+id+'" aria-label="'+label+'">'+Object.entries(values).map(([v,t])=>'<option value="'+esc(v)+'" '+(selected===v?"selected":"")+'>'+esc(t)+'</option>').join("")+'</select>';
const abcSelect=(id,selected)=>optionSelect(id,{"":"All ABC categories","A":"A","B":"B","C":"C","N/A":"N/A (no sales)"},selected,"ABC category");
const exScope=()=>EX().summary.start+" – "+EX().summary.end+"<br>12 complete months · merchandise";
const exNumber=x=>Number(x)||0;
const exRate=(numerator,denominator)=>denominator>0?100*numerator/denominator:null;
const exSignedMoney=x=>(x>0?"+":"")+money(x);
function exMarketData(d,market){return market?d.country_products.filter(x=>x.Country===market):d.products}
function exExport(rows,name){
 if(!rows.length)return;
 const keys=[...new Set(rows.flatMap(r=>Object.keys(r)))];
 const cell=v=>{let s=String(v??"");if(typeof v==="string"&&/^[=+\-@\t\r]/.test(s))s="'"+s;return '"'+s.replaceAll('"','""')+'"'};
 const csv=[keys.join(","),...rows.map(r=>keys.map(k=>cell(r[k])).join(","))].join("\r\n");
 const url=URL.createObjectURL(new Blob([csv],{type:"text/csv;charset=utf-8"}));const a=document.createElement("a");a.href=url;a.download=name+".csv";a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);
}
function geo(){
 const d=EX(),s=d.summary, market=d.countries.find(x=>x.Country===geoMarket), m=geoMarket?(market||{gross_sales:0,net_sales:0,orders:0,return_value:0,aov:null}):{...s,aov:s.gross_sales/s.orders};
 const select=countrySelect("geoMarket",geoMarket),metricMap={net_sales:"Net sales",gross_sales:"Gross sales",orders:"Orders",return_value:"Return value",value_return_rate:"Return value rate"};
 const metricFmt=geoMetric==="orders"?n:geoMetric==="value_return_rate"?pct:short, exact=geoMetric==="orders"?n:geoMetric==="value_return_rate"?pct:money;
 let out=title("Geographic performance","Compare markets and identify sales or return concentration.",exScope());
 out+='<div class="filter">'+select+optionSelect("geoMetric",metricMap,geoMetric,"Geographic metric")+'</div>';
 out+='<div class="kpis">'+kpi("Net product sales",short(m.net_sales),geoMarket?esc(geoMarket):"All markets")+kpi("Orders",n(m.orders),"Distinct merchandise invoices")+kpi("Average gross order value",money(m.aov,2),"Gross product sales / orders")+kpi("Return value rate",pct(exRate(m.return_value,m.gross_sales)),"Returns / gross sales")+'</div>';
 const ranked=d.countries.filter(x=>x[geoMetric]!=null).sort((a,b)=>b[geoMetric]-a[geoMetric]).slice(0,12);
 out+='<div class="layout">'+panel("Leading countries",metricMap[geoMetric]+" · all markets",barRows(ranked.map(x=>({label:x.Country,value:x[geoMetric],color:x.Country===geoMarket?gold:green})),Math.max(1,...ranked.map(x=>Math.abs(x[geoMetric]))),metricFmt));
 out+=panel("Month-by-month comparison",geoMarket?esc(geoMarket):"All countries · aligned by month",chartMarkup("geoTrend",[[periodLabel(DATA.years[0]),gray],[periodLabel(DATA.years[1]),green]]))+'</div>';
 const now=new Map(d.countries.map(x=>[x.Country,x])),prior=new Map(DATA.extended[0].countries.map(x=>[x.Country,x]));
 let rows=[...new Set([...now.keys(),...(year?prior.keys():[])])].map(c=>{let x=now.get(c)||{Country:c,gross_sales:0,net_sales:0,orders:0,return_value:0,aov:null,value_return_rate:null};let old=prior.get(c);return {...x,change:year&&old&&old.gross_sales>0?100*(x.gross_sales/old.gross_sales-1):null}}).sort((a,b)=>b.net_sales-a.net_sales);
 out+=panel("Market scorecard","All observed countries · click country filter above for product-level analysis.",table(["Country","Gross sales","Net sales","Orders","Avg. order","Return value","Return rate","Gross YoY"],rows.map(x=>[esc(x.Country),money(x.gross_sales),money(x.net_sales),n(x.orders),money(x.aov,2),money(x.return_value),pct(x.value_return_rate),year?pct(x.change):"—"]))+'<p class="meta">Invoice counts are distinct within each country; they need not sum to the all-country order count. Rates compare return and sale flows, not matched purchases.</p>');
 main.innerHTML=out;document.getElementById("geoMarket").onchange=e=>{geoMarket=e.target.value;render()};document.getElementById("geoMetric").onchange=e=>{geoMetric=e.target.value;render()};
 const labels=["Dec","Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov"];
 const series=exYears().map((d,i)=>{const start=new Date(d.summary.start+"-01T00:00:00Z");let months=Array.from({length:12},(_,k)=>new Date(Date.UTC(start.getUTCFullYear(),start.getUTCMonth()+k,1)).toISOString().slice(0,7));let vals=months.map(month=>{const r=d.country_month.filter(x=>x.Month===month&&(!geoMarket||x.Country===geoMarket));if(geoMetric==="value_return_rate")return exRate(sum(r,"return_value"),sum(r,"gross_sales"));if(geoMetric==="orders"&&!geoMarket){return DATA.years[i].monthly.find(x=>x.Month===month)?.orders??0}return sum(r,geoMetric)});return {name:periodLabel(DATA.years[i]),color:i?green:gray,values:vals}});
 // Trend renderer expects defined numerical points. For return rates with missing sales,
 // or negative net sales, present the exact monthly values in a table rather than imply zeros.
 if(series.some(s=>s.values.some(v=>v==null||v<0))){document.getElementById("geoTrend").parentElement.outerHTML=table(["Month",...series.map(s=>s.name)],labels.map((l,i)=>[l,...series.map(s=>exact(s.values[i]))]))}
 else lineChart("geoTrend",labels,series,metricFmt,exact);
}
function exCompareProducts(market){
 let current=exMarketData(EX(),market),previous=exMarketData(DATA.extended[0],market);
 let map=new Map(previous.map(x=>[x.SKU,x])),now=new Map(current.map(x=>[x.SKU,x]));
 return [...new Set([...now.keys(),...(year?map.keys():[])])].map(k=>{
  let a=now.get(k),b=map.get(k);
  let row=a||{SKU:k,description:b.description,Category:b.Category,gross_sales:0,net_sales:0,units_sold:0,orders:0,return_value:0,returned_units:0,unit_return_rate:null,value_return_rate:null};
  return {...row,change_value:year?row.gross_sales-(b?.gross_sales||0):null,change_pct:year&&b?.gross_sales>0?(row.gross_sales/b.gross_sales-1)*100:null,observed:a?"Observed":"Not observed this period",category_source:a?"Current":"Prior"};
 })
}
function leaders(){
 if(!year&&["growth","decline"].includes(leaderMetric))leaderMetric="gross_sales";
 let metricMap={gross_sales:"Gross sales",units_sold:"Units sold",orders:"Order count",...(year?{growth:"Largest sales increase (£)",decline:"Largest sales decrease (£)"}:{})};
 let out=title("Product performance","Rank products by commercial contribution and year-on-year change.",exScope());
 out+='<div class="filter">'+countrySelect("leaderMarket",leaderMarket)+abcSelect("leaderABC",leaderABC)+optionSelect("leaderMetric",metricMap,leaderMetric,"Rank by")+'<input id="leaderSearch" aria-label="Search products" placeholder="Search SKU or description…" value="'+esc(leaderSearch)+'"><button class="export" id="leaderExport">Export ranking</button></div><div id="leadersContent"></div>';
 main.innerHTML=out;
 const candidates=exCompareProducts(leaderMarket);
 function rows(){return candidates.filter(x=>(!leaderABC||x.Category===leaderABC)&&(!leaderSearch||(" "+x.SKU+" "+(x.description||"")).toLowerCase().includes(leaderSearch.toLowerCase()))&&(leaderMetric==="growth"?x.change_value>0:leaderMetric==="decline"?x.change_value<0:x[leaderMetric]>0)).sort((a,b)=>leaderMetric==="growth"?b.change_value-a.change_value:leaderMetric==="decline"?a.change_value-b.change_value:b[leaderMetric]-a[leaderMetric])}
 function update(){const all=rows(),top=all.slice(0,20),chart=all.slice(0,10),value=x=>["growth","decline"].includes(leaderMetric)?x.change_value:x[leaderMetric],formatter=["growth","decline"].includes(leaderMetric)?exSignedMoney:leaderMetric==="gross_sales"?short:n;
 document.getElementById("leadersContent").innerHTML=panel("Top 10 products",metricMap[leaderMetric]+" · "+(leaderMarket?esc(leaderMarket):"all countries"),chart.length?barRows(chart.map(x=>({label:x.SKU+" · "+(x.description||""),value:value(x),color:value(x)<0?red:green})),Math.max(1,...chart.map(x=>Math.abs(value(x)))),formatter):"<p>No products meet the selected filters.</p>")+'<div style="height:16px"></div>'+panel("Top 20 ranked products",n(all.length)+" eligible products · ABC is based on worldwide full-month gross sales.",table(["SKU / description","ABC","Gross sales","Units","Orders",...(year?["YoY change","YoY %"]:[])],top.map(x=>[esc(x.SKU)+"<br><span class='muted'>"+esc(x.description)+"</span>",esc(x.Category)+(x.category_source==="Prior"?" (prior)":""),money(x.gross_sales),n(x.units_sold),n(x.orders),...(year?[exSignedMoney(x.change_value),pct(x.change_pct)]:[])]))+'<p class="meta" style="margin-top:12px">YoY £ changes include products observed in just one period; absent sales count as zero. Percentage changes require a positive prior-year denominator. Absence of sales does not establish discontinuation or stockout.</p>');
 document.getElementById("leaderExport").disabled=!all.length}
 for(const [id,set] of [["leaderMarket",v=>leaderMarket=v],["leaderABC",v=>leaderABC=v],["leaderMetric",v=>leaderMetric=v]])document.getElementById(id).onchange=e=>{set(e.target.value);render()};
 document.getElementById("leaderSearch").oninput=e=>{leaderSearch=e.target.value;update()};document.getElementById("leaderExport").onclick=()=>exExport(rows(),"product_ranking_"+curr().label);update();
}
function returns(){
 const d=EX(),market=d.countries.find(x=>x.Country===returnMarket),s=returnMarket?(market||{return_value:0,returned_units:0,gross_sales:0,units_sold:0}):d.summary;
 let metrics={return_value:"Return value (£)",returned_units:"Returned units",unit_return_rate:"Unit return rate",value_return_rate:"Value return rate"};
 let out=title("Returns & product risk","Find financially material or unusually high-return merchandise.",exScope());
 out+='<div class="filter">'+countrySelect("returnMarket",returnMarket)+abcSelect("returnABC",returnABC)+optionSelect("returnMetric",metrics,returnMetric,"Rank by")+'<input id="returnSearch" aria-label="Search products" placeholder="Search SKU or product…" value="'+esc(returnSearch)+'"></div>';
 out+='<div class="kpis">'+kpi("Return value",short(s.return_value),"Classified merchandise returns")+kpi("Returned units",n(s.returned_units),"Negative quantities, absolute units")+kpi("Unit return rate",pct(exRate(s.returned_units,s.units_sold)),"Returned units / sold units")+kpi("Value return rate",pct(exRate(s.return_value,s.gross_sales)),"Return value / gross sales")+'</div>';
 out+='<section class="panel wide"><div class="panelhead"><div><h2>Risk screening</h2><p>Thresholds apply to rate-based rankings only. Value and volume rankings include all items with returns.</p></div><button class="export" id="returnExport">Export ranking</button></div><div class="filter"><label for="minUnits">Minimum sold units</label><input id="minUnits" type="number" min="1" step="1" style="max-width:100px;min-width:85px" value="'+minimumUnits+'"><label for="minOrders">Minimum sale orders</label><input id="minOrders" type="number" min="1" step="1" style="max-width:100px;min-width:85px" value="'+minimumOrders+'"></div><div id="returnContent"></div></section>';
 out+='<div class="note"><strong>Important:</strong> return and cancellation lines are not linked to the original purchase; returns may relate to sales in a previous period. Rates can exceed 100% and are undefined with no observed sale denominator. These are screening signals, not proof of product defects or reputational damage.</div>';
 main.innerHTML=out;
 const base=exMarketData(d,returnMarket);
 function rows(){const isRate=returnMetric.endsWith("_rate");return base.filter(x=>x.returned_units>0&&(!returnABC||x.Category===returnABC)&&(!returnSearch||(" "+x.SKU+" "+(x.description||"")).toLowerCase().includes(returnSearch.toLowerCase()))&&(!isRate||(x.units_sold>=minimumUnits&&x.orders>=minimumOrders&&x[returnMetric]!=null))).sort((a,b)=>b[returnMetric]-a[returnMetric])}
 function update(){let all=rows(),top=all.slice(0,20),chart=all.slice(0,10),fmt=returnMetric.endsWith("_rate")?pct:returnMetric==="return_value"?money:n;
 let only=base.filter(x=>x.returned_units>0&&x.units_sold===0).length;
 document.getElementById("returnContent").innerHTML='<p class="meta" style="margin-bottom:13px">'+n(all.length)+" eligible items · "+n(only)+' return-only items in selected market (rate unavailable).</p>'+ (chart.length?barRows(chart.map(x=>({label:x.SKU+" · "+(x.description||""),value:x[returnMetric],color:red})),Math.max(1,...chart.map(x=>x[returnMetric])),fmt):"<p>No products meet the current filters.</p>")+'<div style="height:15px"></div>'+table(["SKU / description","ABC","Units sold","Returned","Gross sales","Return value","Unit rate","Value rate"],top.map(x=>[esc(x.SKU)+"<br><span class='muted'>"+esc(x.description)+"</span>",esc(x.Category),n(x.units_sold),n(x.returned_units),money(x.gross_sales),money(x.return_value),pct(x.unit_return_rate),pct(x.value_return_rate)]));
 document.getElementById("returnExport").disabled=!all.length;
 }
 for(const [id,set] of [["returnMarket",v=>returnMarket=v],["returnABC",v=>returnABC=v],["returnMetric",v=>returnMetric=v]])document.getElementById(id).onchange=e=>{set(e.target.value);render()};
 document.getElementById("returnSearch").oninput=e=>{returnSearch=e.target.value;update()};
 for(const [id,set] of [["minUnits",v=>minimumUnits=v],["minOrders",v=>minimumOrders=v]])document.getElementById(id).onchange=e=>{let v=Math.max(1,Math.floor(Number(e.target.value)||1));e.target.value=v;set(v);update()};
 document.getElementById("returnExport").onclick=()=>exExport(rows(),"return_ranking_"+curr().label);update();
}
"""

if __name__ == "__main__":
    main()
