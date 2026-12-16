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
        self.assertEqual(Counter(labels), {k:n*32 for k,n in weights.items()})
        for i in range(0,len(labels),128):
            c = Counter(labels[i:i+128])
            self.assertTrue(all(abs(c[k] - n/4) <= .5 for k,n in weights.items()))
        for pct in range(1,101):
            size = qp.Budget(pct).windows
            self.assertEqual(mix.schedule(size),full[:size])
            c = Counter(labels[:size])
            self.assertTrue(all(abs(c[k] - size*n/512) < 1 for k,n in weights.items()))
        for k,(n,*_) in mix.sources.CODE.items():
            self.assertEqual(full.count(k),n*64)

    def test_incremental_mix_and_resume(self):
        labels = list(cal.WEB) + list(mix.sources.LANG) + list(mix.sources.CODE)
        requests = Counter()
        def row(label, i):
            requests[label] += 1
            return np.full(1024,100*labels.index(label)+i,dtype="<i4")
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
            with self.assertRaisesRegex(ValueError,"same tokens"):
                qp.prepare(root,cache,"tok",2,job)
            corrupted = next(cache.glob("mix-*.safetensors"))
            with corrupted.open("r+b") as f:
                f.seek(-1,2)
                f.write(b"\xff")
            with self.assertRaisesRegex(ValueError,"cache"):
                qp.prepare(root,cache,"tok",1,job)

    def test_bound_checkpoint_is_not_upgraded(self):
        job = SimpleNamespace(state={"identity":{}})
        cal.enable_for_new_job(job,"high",50)
        self.assertNotIn("gsq_plus_recipe",job.state)
