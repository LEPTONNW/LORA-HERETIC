# SPDX-License-Identifier: AGPL-3.0-or-later
"""No network or model weights required."""
import sqlite3
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from heretic import quant_plus as plus, quant_calibration as cal, quant_plus_unique as uq


class SinglePassTests(TestCase):
    def test_preserve_repeat_schedules(self):
        for recipe in (plus.MIX_RECIPE,plus.GROW_RECIPE,plus.UNIQUE_RECIPE):
            job = NS(state=dict(identity={},gsq_plus_recipe=recipe))
            cal.enable_for_new_job(job,"high",100)
            self.assertEqual(job.state["gsq_plus_recipe"],recipe)
        job = NS(state={})
        cal.enable_for_new_job(job,"high",100)
        self.assertEqual(job.state["gsq_plus_recipe"],plus.UNIQUE_RECIPE)

    def test_cache_prefix_resume_coverage_and_corruption(self):
        order = ["general","math"]*6
        def row(n):
            return np.full(1024,n,dtype="<i4")
        ids = np.stack([row(n) for n in range(4)])
        pos = np.tile(np.arange(1024,dtype="<i4"),(4,1))
        prefix = (ids,pos,np.zeros_like(ids))
        def store(db,n):
            return uq._Store(db,order[:n],None,{uq.hashlib.sha256(r).digest() for r in ids},prefix,{})
        def packed(tok,label,ids):
            return ids+100,None,None
        with TemporaryDirectory() as tmp, patch.object(cal,"_chat_window",packed):
            path = Path(tmp).resolve()/"cache.sqlite3"
            with uq.closing(sqlite3.connect(path)) as db:
                st=store(db,8)
                self.assertFalse(st.add("general",row(0),"src",0,{}))
                for n in (4,6,5):
                    self.assertTrue(st.add(order[n],row(n),"src",1,{}))
                st.commit()
                with self.assertRaisesRegex(ValueError,"Incomplete|insufficient"):
                    st.verify()
            with uq.closing(sqlite3.connect(path)) as db:
                st=store(db,8)
                self.assertEqual(st.previous("math"),("src",1))
                self.assertEqual(st.left("math"),1)
                self.assertFalse(st.add("math",row(4),"src",1,{}))
                st.add("math",row(7),"src",1,{})
                st.commit()
                old=st.verify()
                self.assertEqual(st.verify(),old)
                st=store(db,12)
                for n in (8,9,10,11):
                    self.assertTrue(st.add(order[n],row(n),"src",2,{}))
                st.commit()
                self.assertNotEqual(st.verify(),old)
                self.assertEqual(store(db,8).verify(),old)
            result=uq.PagedCalibration(plus.SinglePass(12),{},None,prefix,path)
            tokens,positions,segments=result.read_batch(2,10)
            self.assertEqual(tokens[:,0].tolist(),[2,3,4,5,106,107,8,9,110,111])
            self.assertEqual(positions[:,128].tolist(),[128,128,128,128,0,0,128,128,0,0])
            self.assertEqual(segments[:,128].tolist(),[0,0,0,0,1,1,0,0,1,1])
            with uq.closing(sqlite3.connect(path)) as db:
                db.execute("UPDATE windows SET packed=? WHERE slot=7",(b"bad",))
                db.commit()
                with self.assertRaisesRegex(ValueError,"Damaged"):
                    store(db,12).verify()
            with self.assertRaisesRegex(ValueError,"Damaged"):
                result.read_batch(4,4)

    def test_no_web_shards_cannot_trigger_repetition(self):
        prefix=(np.empty((0,1024),dtype="<i4"),None,None)
        with (uq.closing(sqlite3.connect(":memory:")) as db,
              patch.object(uq,"_web_shards",return_value=[])):
            st=uq._Store(db,["math"]*3,None,set(),prefix,{})
            with self.assertRaisesRegex(ValueError,"FineWeb-Edu.*math.*3"):
                uq._web(None,st)

    def test_multishard_shortage_stays_explicit(self):
        visited=[]
        def sample(client,source,tokenizer):
            visited.append((source["shard"],source["start_group"]))
            yield np.full(1024,len(visited),dtype="<i4"),dict(group=2)
        src=dict(name="kor_Hang",shard="a")
        prefix=(np.empty((0,1024),dtype="<i4"),None,None)
        with (uq.closing(sqlite3.connect(":memory:")) as db,
              patch.object(uq,"_source_shards",return_value=[("a",50),("b",50)]),
              patch.object(uq.sources,"_language",sample),
              patch.object(cal,"_chat_window",lambda tok,label,ids:(ids,None,None))):
            st=uq._Store(db,["kor_Hang"]*3,None,set(),prefix,{"kor_Hang":[]})
            with self.assertRaisesRegex(ValueError,"missing 1"):
                uq._other(None,st,src)
            self.assertEqual(st.done["kor_Hang"],2)
            self.assertEqual(visited,[("a",0),("b",0)])
            uq._other(None,st,src)
            self.assertEqual(visited[-1],("b",2))
            st.verify()
