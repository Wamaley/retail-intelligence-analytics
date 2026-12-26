import unittest
import pandas as pd
from retail_finalize import split_coverage,full_merch
from retail_validation import adjusted_asof
class PortfolioTests(unittest.TestCase):
    def test_issue_coverage(self):
        w=pd.DataFrame([[2,2,2,2,2,2,2,2,2,2,4,4],[0,0,0,0,0,0,0,0,4,2,3,3],[0,0,0,0,0,0,0,0,0,0,5,5]])
        c,stats=split_coverage(w,10)
        self.assertEqual(c["validation_new_skus"],1)
        self.assertEqual(c["unseen_at_issue_skus"],1)
        self.assertEqual(c["validation_new_units"],6)
        self.assertEqual(c["unseen_at_issue_units"],10)
        self.assertEqual(stats["absolute_error_sum"],0)
    def test_cutoff_pair(self):
        d=pd.DataFrame({"Invoice":["100","C100"],"StockCode":["12345","12345"],"Quantity":[10,-10],"Price":[2.,2.],"InvoiceDate":pd.to_datetime(["2011-12-01 10:00","2011-12-01 10:16"]),"Country":["UK","UK"],"Customer ID":[1,1]})
        m=full_merch(d);sales=m.iloc[:1].copy();sales["Week"]=sales.InvoiceDate.dt.to_period("W-SUN")
        w=pd.DataFrame([[10.]],index=["12345"],columns=pd.period_range("2011-12-01",periods=1,freq="W-SUN"))
        self.assertEqual(adjusted_asof(m,sales,w,pd.Timestamp("2011-12-01 10:10")).iat[0,0],10)
        self.assertEqual(adjusted_asof(m,sales,w,pd.Timestamp("2011-12-01 10:20")).iat[0,0],0)
if __name__=="__main__":unittest.main()
