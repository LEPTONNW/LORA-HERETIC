# SPDX-License-Identifier: AGPL-3.0-or-later
"""Offline public calibration fixtures. No network, weight files or live cache."""
import gzip
import hashlib
import tempfile
from collections import Counter
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from heretic import quant_calibration as cal, quant_sources as qs


class Tokens:
    def get_vocab_size(self):
        return 300000


class SourceTests(TestCase):
    def test_licenses_and_integrity(self):
        raw = b"hello"*1000
        sample = dict(language="Python", license_type="permissive", detected_licenses=["MIT"],
                      score=3., src_encoding="UTF-8", length_bytes=len(raw), path="/main.py",
                      repo_name="sample", blob_id=hashlib.sha1(raw).hexdigest())
        self.assertTrue(qs._allowed(sample, "Python"))
        for diff in (dict(license_type="no_license"), dict(detected_licenses=[]),
                     dict(detected_licenses=["MIT","unknown"]), dict(language="Java"),
                     dict(score=2.), dict(path="/vendor/main.py"), dict(src_encoding="other")):
            self.assertFalse(qs._allowed(dict(sample,**diff), "Python"))
        packed = gzip.compress(raw)
        self.assertEqual(qs._decode_blob(packed, sample), raw.decode())
        self.assertIsNone(qs._decode_blob(packed, dict(sample,length_bytes=4999)))
        with self.assertRaisesRegex(ValueError, "digest"):
            qs._decode_blob(packed, dict(sample,blob_id="0"*40))

    def test_sparse_java_scan_continues_after_32_groups_and_reuses_complete_cache(self):
        # The first 32 row groups supply only 23 usable documents.
        from types import SimpleNamespace
        source = dict(next(s for s in qs._sources() if s["name"] == "Java"), count=32)
        visited = []
        def group(index, **kwargs):
            visited.append(index)
            sample = dict(language="Java", license_type="permissive", detected_licenses=["MIT"],
                          score=3., src_encoding="UTF-8", length_bytes=5000, path="/Example.java",
                          repo_name=f"repo{index}", blob_id=f"{index:040x}")
            if 23 <= index < 32:
                sample["license_type"] = "unknown"
            return SimpleNamespace(to_pylist=lambda: [sample])

        tok = Tokens()
        tok.decode = lambda *a, **kw: "call();\n"*16
        def tokens(tokenizer, text):
            return [int(text)]*qs.LENGTH

        with (tempfile.TemporaryDirectory() as tmp,
              patch("pyarrow.parquet.ParquetFile") as reader,
              patch.object(qs, "_tokens", side_effect=tokens),
              patch.object(qs, "_blob", side_effect=lambda _, r: str(int(r["blob_id"],16))) as blob):
            table = reader.return_value.__enter__.return_value
            table.num_row_groups = 4091
            table.read_row_group.side_effect = group
            root = Path(tmp).resolve()
            ids, info = qs._cached(source, None, root, tok, "test")
            self.assertEqual(visited, list(range(41)))
            self.assertEqual(ids.shape, (32, 1024))
            self.assertEqual([r["group"] for r in info["documents"]], list(range(23))+list(range(32,41)))
            self.assertEqual(blob.call_count, 32)
            cached, _ = qs._cached(source, None, root, tok, "test")
            np.testing.assert_array_equal(cached, ids)
            reader.assert_called_once()
            self.assertEqual(reader.call_args.args[0].limit, cal.LIMIT)

    def test_expanded_data_strata_and_cache(self):
        web = {}
        indices = iter(range(1, 1000))
        for k,n in cal.EDU.items():
            web[k] = np.array([[next(indices)]*1024 for _ in range(n)], dtype="<i4")
        stub = Tokens(),web,dict(license="ODC-By",topics="heuristic",tokenizer="test")
        sources = list(qs._sources())
        starts = {src["name"]:1000+100*i for i,src in enumerate(sources)}
        def fake_download(client, source, tokenizer):
            for i in range(source["count"]):
                value = starts[source["name"]] + i
                record = dict(group=0, row=i)
                if source["name"] in qs.CODE:
                    record.update(language=qs.CODE[source["name"]][3], license_type="permissive",
                                  detected_licenses=["MIT"], score=3.5, src_encoding="UTF-8",
                                  length_bytes=8500, repo_name="demo", path="/example",
                                  blob_id=f"{value:040x}")
                yield [value]*1024, record
        with (tempfile.TemporaryDirectory() as tmp,
              patch.object(cal,"web_cache",return_value=stub),
              patch.object(cal,"_local",side_effect=AssertionError("unexpected local calibration")),
              patch.object(qs,"_code",side_effect=fake_download) as code,
              patch.object(qs,"_language",side_effect=fake_download) as lang):
            root = Path(tmp).resolve()
            (ids, _, _), info = cal.build(root,"high",root)
            self.assertEqual(info["sources"]["fineweb_edu"]["license"],"ODC-By")
            self.assertNotIn("license",info)
            self.assertEqual((info["web_tokens"],info["fineweb2_tokens"],info["stack_tokens"],
                              info["local_tokens"],info["tokens"]), (393216,65536,65536,0,524288))
            self.assertNotIn("esc_can",info["windows"])
            schedule = cal.kl_schedule(info,32)
            self.assertEqual(Counter(map(len,schedule["batches"])),{16:32})
            self.assertEqual(sorted(i for b in schedule["batches"] for i in b),list(range(512)))
            for batch in schedule["batches"]:
                hits = Counter((int(n)-1000)//100 for n in ids[batch,0] if 1000<=n<5000)
                self.assertEqual((hits[0], hits[1]+hits[2], sum(hits.values())),(1,1,4))
            (small, _, _), reduced = cal.build(root,"balanced",root)
            self.assertEqual(reduced["tokens"],262144)
            self.assertNotIn("esc_can",reduced["windows"])
            self.assertTrue(set(small[:,0]) < set(ids[:,0]))
            self.assertEqual((code.call_count,lang.call_count),(8,3))
            for src in sources:
                self.assertEqual(reduced["sources"][src["name"]]["count"],src["count"]//2)
            path = next(root.glob("mixed-Python-*.safetensors"))
            with path.open("r+b") as f:
                f.seek(-1, 2)
                f.write(b"\xff")
            with self.assertRaisesRegex(ValueError, "Invalid Python"):
                cal.build(root,"high",root)
