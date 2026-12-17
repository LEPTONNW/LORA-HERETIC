# SPDX-License-Identifier: AGPL-3.0-or-later
"""Offline schedules and synthetic, checksummed source caches."""
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np
from tokenizers import Tokenizer, models

from heretic import quant_calibration as cal, quant_plus as qp, quant_plus_mix as mix


class ProportionalTests(TestCase):
    def test_every_percentage_and_cohort(self):
        weights = cal.LAYOUTS[cal.ALIGNED]
        full = mix.schedule(qp.Budget(100).windows)
        labels = ["code" if k in mix.sources.CODE else k for k in full]
        self.assertEqual(Counter(labels), {k:n*640 for k,n in weights.items()})
        for i in range(0,len(labels),128):
            c = Counter(labels[i:i+128])
            self.assertTrue(all(abs(c[k] - n/4) <= .5 for k,n in weights.items()))
        for pct in range(1,101):
            size = qp.Budget(pct).windows
            self.assertEqual(mix.schedule(size),full[:size])
            c = Counter(labels[:size])
            self.assertTrue(all(abs(c[k] - size*n/512) < 1 for k,n in weights.items()))
        for k,(n,*_) in mix.sources.CODE.items():
            self.assertEqual(full.count(k),n*1280)

    def test_incremental_mix_and_resume(self):
        labels = list(cal.WEB) + list(mix.sources.LANG) + list(mix.sources.CODE)
        requests = Counter()
        def row(label, i):
            requests[label] += 1
            return np.full(1024,128*labels.index(label)+i,dtype="<i4")
        def web(client,tok,wanted,pools,checkpoint):
            for label,count in wanted.items():
                for i in range(len(pools[label]),count):
                    pools[label].append((row(label,i),[1,i,3,"hash","host",0]))
        def sample(client,src,tok):
            label = src["name"]
            for i in range(len(src["previous"]),src["count"]):
                doc = dict(group=1,row=i,host=str(i))
                if label in mix.sources.CODE:
                    doc.update(language=mix.sources.CODE[label][3],license_type="permissive",
                               detected_licenses=["MIT"],score=3.5,src_encoding="UTF-8",
                               length_bytes=8500,repo_name=str(i),path="/example",blob_id=f"{i:040x}")
                yield row(label,i),doc
        def job_for(p):
            state = {}
            job = SimpleNamespace(state=state, save=state.update)
            # A job created before the expanded presets retains its original cache.
            state.update(identity={}, gsq_plus_recipe=qp.MIX_RECIPE)
            cal.enable_for_new_job(job,"high",p)
            return job
        with (TemporaryDirectory() as tmp,patch.object(mix,"_collect_web",web),
              patch.object(mix.sources,"_language",sample),patch.object(mix.sources,"_code",sample),
              patch.object(qp,"_encode",side_effect=AssertionError("unexpected legacy path"))):
            root = Path(tmp).resolve()
            Tokenizer(models.WordLevel({str(n):n for n in range(2000)})).save(str(root/"tokenizer.json"))
            cache = root/"cache"
            job = job_for(1)
            a = qp.prepare(root,cache,"tok",1,job)
            self.assertEqual(sum(requests.values()),164)
            self.assertEqual(a.metadata["topic_windows"]["code"],41)
            b = qp.prepare(root,cache,"tok",2,job_for(2))
            c = qp.prepare(root,cache,"tok",1,job)
            self.assertEqual(sum(requests.values()),b.budget.windows)
            self.assertEqual(a.metadata,c.metadata)
            self.assertTrue(np.array_equal(a.ids,b.ids[:164]))
            # Refinement reads the seed prefix, only extends its private pool,
            # and a later smaller job still sees the exact original rows.
            original = {p.name:p.read_bytes() for p in cache.glob("mix-*.safetensors")}
            def extra(client, tok, wanted, pools, checkpoint):
                for label,count in wanted.items():
                    for i in range(len(pools[label]),count):
                        pools[label].append((row(label,i),[1,i,3,"hash","host",0,1]))
            with patch.object(mix,"_refine_web",extra):
                large=mix.collect_mix(root,cache,"tok",512,"test",unique_refine=True)
            self.assertEqual(sum(requests.values()),512)
            self.assertEqual(original,{p.name:p.read_bytes() for p in cache.glob("mix-*.safetensors")})
            self.assertEqual(sum(large[4][0]["shard_windows"].values()),
                             sum(large[6][name] for name in cal.WEB))
            with patch.object(mix,"downloading",side_effect=AssertionError("unexpected download")):
                small=mix.collect_mix(root,cache,"tok",164,"test",unique_refine=True)
            np.testing.assert_array_equal(small[0],large[0][:164])
            np.testing.assert_array_equal(b.ids,large[0][:len(b.ids)])
            with self.assertRaisesRegex(ValueError,"same tokens"):
                qp.prepare(root,cache,"tok",2,job)
            corrupted = next(cache.glob("mix-*.safetensors"))
            with corrupted.open("r+b") as f:
                f.seek(-1,2)
                f.write(b"\xff")
            with self.assertRaisesRegex(ValueError,"cache"):
                qp.prepare(root,cache,"tok",1,job)

    def test_refine_web_resumes_at_last_partial_group_and_uses_next_shard(self):
        visited=[]
        pools={"math":[(None,[9,10,4,"sha","domain",123,2])]}
        def select(tokenizer, source, counts, *, pools, checkpoint):
            visited.append((source.shard_index,source.start_group))
            if source.shard_index==3:
                pools["math"].append((None,[0,1,4,"next","another",0,3]))
        with patch.object(cal,"_select",side_effect=select):
            mix._refine_web(None,None,{"math":2},pools,lambda *_:None)
        self.assertEqual(visited,[(2,123),(3,0)])

    def test_finished_topic_skips_already_scanned_shard(self):
        counts={"general":1,"math":2}
        pools={"general":[], "math":[(None,[9,10,4,"sha","domain",123,2])]}
        with cal._SequentialShard(None) as source:
            source.shard_index=1
            self.assertTrue(source.needs_shard(pools,counts))
            pools["general"].append((None,[1,0,3,"hash","domain",1,1]))
            self.assertFalse(source.needs_shard(pools,counts))
            source.shard_index=2
            self.assertTrue(source.needs_shard(pools,counts))

    def test_parquet_read_ahead_respects_offsets_and_end(self):
        raw=bytes(range(40))
        spans=[]
        def read(source,size):
            start=source.pos
            source.pos+=size
            spans.append((start,size))
            return raw[start:source.pos]
        with patch.object(qp._RemoteShard,"read",read), cal._SequentialShard(None) as source:
            source.size=len(raw)
            source.span=16
            self.assertEqual(source.read(2),raw[:2])
            source.seek(4)
            self.assertEqual(source.read(5),raw[4:9])
            source.seek(35)
            self.assertEqual(source.read(9),raw[35:])
            self.assertEqual(source.read(4),b"")
            source.seek(0)
            self.assertEqual(source.read(24),raw[:24])
        self.assertEqual(spans,[(0,16),(35,5),(0,24)])

    def test_bound_checkpoint_is_not_upgraded(self):
        job = SimpleNamespace(state={"identity":{}})
        cal.enable_for_new_job(job,"high",50)
        self.assertNotIn("gsq_plus_recipe",job.state)
