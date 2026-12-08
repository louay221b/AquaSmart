import unittest, sys
from pathlib import Path
import pandas as pd
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import audit_weighings as a
class Tests(unittest.TestCase):
    def test_dates(self):
        t,clock=a.parse_time(pd.Series(['2021-06-19','19-06-2021','2021-06-19 23:00:00+01:00','2021-06-19 23:00:00 UTC','invalid']))
        self.assertEqual(t.iloc[0],t.iloc[1]);self.assertEqual(t.iloc[2],t.iloc[3]);self.assertEqual(t.iloc[2].hour,23);self.assertEqual(clock.tolist(),[False,False,True,True,False]); self.assertTrue(pd.isna(t.iloc[4]))
    def test_event_and_interpolation(self):
        dates=pd.date_range('2021-06-19',periods=15,freq='D'); rows=[]
        for k,d in enumerate(dates):
            for h in range(12):
                rows.append(dict(date=str(d+pd.Timedelta(hours=h)),weight=10+k,length=3+k/14,temperature=22 if k<14 else 39,**{'dissolved oxygen':7,'ph':7,'turbidity':5,'ammonia':.1,'nitrate':2}))
        rows.append(dict(date='2021-07-17',weight=38,length=5)) # fish-only label, no sensor readings
        events,diagnostics,report,_=a.read_pond(pd.DataFrame(rows),'test')
        self.assertEqual(len(events),3);self.assertEqual(len(diagnostics),13);self.assertTrue(all(d['within_tolerance'] for d in diagnostics));self.assertEqual(events[1]['temperature'],22);self.assertTrue(events[1]['eligible_14days']);self.assertEqual(events[2]['date_only_weight_rows'],1);self.assertFalse(events[2]['eligible_3days'])
    def test_timestamp_priority(self):
        self.assertEqual(a.timestamp_col(['created_at','Date']), 'created_at')
        self.assertEqual(a.timestamp_col(['Date','created_at']), 'created_at')
        self.assertEqual(a.timestamp_col(['Date']), 'Date')
        with self.assertRaises(ValueError): a.timestamp_col(['Date','time'])
        raw=pd.DataFrame([dict(created_at='2021-06-19 12:00:00',Date='2021-07-03',weight=10,length=3,temperature=22,**{'dissolved oxygen':7,'ph':7,'turbidity':5,'ammonia':.1,'nitrate':2})])
        events,_,report,_=a.read_pond(raw,'test')
        self.assertEqual(report['timestamp_column'],'created_at')
        self.assertEqual([e['date'] for e in events],['2021-06-19'])
    def test_conflicts(self):
        self.assertEqual(a.mode_info(pd.Series([1,2])),(None,2,1,True));self.assertEqual(a.mode_info(pd.Series([1,1,2])),(1.,2,2,False))
    def test_plan_coverage(self):
        p=a.plan();self.assertEqual(len(p['sites']),8);self.assertEqual(len(p['grid']),17)
        c=a.coverage([],p['sites']);self.assertEqual(len(c),64);self.assertTrue(all(x['outer_test']==0 for x in c))
if __name__=='__main__':unittest.main()
