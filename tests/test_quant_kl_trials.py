# SPDX-License-Identifier: AGPL-3.0-or-later
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import numpy as np

from heretic import quant_kl_trials as t


def docs():
    return [dict(label=k, index=i, group=(k if k != "zh" else "ko")+str(i),
                 ids=[i]* (15000 if k == "long" else 200+i))
            for k in t.QUOTAS for i in range(2 if k == "long" else 40)]


def metrics(n, kl, hits):
    return dict(positions=n, kl_divergence=kl, top1_matches=hits,
                top1_agreement_pct=100*hits/n)


class PairedTests(unittest.TestCase):
    def test_mismatched_full_benchmark_geometry_requires_parent_replay(self):
        from heretic import quant_bench
        parent = dict(benchmark={}, device="cpu")
        candidate = dict(benchmark=dict(small_tiles=True), device="cpu")
        with patch.object(quant_bench, '_score', return_value='replayed') as score:
            self.assertEqual(quant_bench.matched_parent('a', None, parent, candidate), 'replayed')
            self.assertTrue(score.call_args.args[-1])
            parent["benchmark"]["small_tiles"] = False
            self.assertEqual(quant_bench.matched_parent('a', None, parent, candidate), 'replayed')
            parent["benchmark"]["small_tiles"] = True
            self.assertIs(quant_bench.matched_parent('a', None, parent, candidate), parent)
            self.assertEqual(score.call_count, 2)

    def test_panels_cover_every_domain_with_independent_groups(self):
        rows = docs()
        a, b = t.panels(rows)
        self.assertEqual((a, b), t.panels(rows[::-1]))
        self.assertFalse({r['group'] for r in a} & {r['group'] for r in b})
        for panel, length in ((a, 4097), (b, 15000)):
            self.assertEqual({r['label'] for r in panel}, set(t.QUOTAS))
            self.assertEqual(max(len(r['ids']) for r in panel), length)
        self.assertTrue(all(len(r["ids"]) == 15000 for r in rows if r["label"] == "long"))
        with self.assertRaisesRegex(ValueError, 'independent'):
            t.panels(rows[:-1])

    def test_reported_scores_choose_best_groups_and_preserve_six_matrix_budget(self):
        # Regression fixture from R05, not a benchmark run.
        delta = dict(g10=6322176, g34=-6322176, q46=-2064384,
                     k8=1204224, k9=1204224, k41=-344064, x=100, y=-100)
        groups = {k: 'mlp' if k.startswith('g') else 'attention' for k in delta}
        current = dict.fromkeys(delta, 'old')
        sizes = {(k, fmt): 10000000 + (d if fmt == 'new' else 0)
                 for k, d in delta.items() for fmt in ('new', 'old')}
        plans = {'parent': {}, 'dp1': dict.fromkeys(delta, 'new'),
                 'swap-mlp-1': dict.fromkeys(('g10','g34'), 'new'),
                 'dp1-attention-0.5': dict.fromkeys(('x','y'), 'new'),
                 'dp1-attention-1.25': dict.fromkeys(('q46','k8','k9','k41'), 'new')}
        values = [(1.0051284,0), (1.0037282,-44), (0.9829150,31),
                  (0.9886563,25), (0.9904369,43)]
        scores = {tag:metrics(13497, kl, 9754+h)
                  for tag,(kl,h) in zip(plans, values, strict=True)}
        final, winners = t.shortlist(plans, scores, current, groups, sizes)
        self.assertNotIn('dp1', final)
        self.assertEqual(winners, dict(mlp='swap-mlp-1', attention='dp1-attention-1.25'))
        self.assertEqual(set(final['best-groups']), set(delta)-{'x','y'})
        second = {'parent':(1.0844582,0), 'swap-mlp-1':(1.0783338,120),
                  'dp1-attention-0.5':(1.0802103,-5), 'dp1-attention-1.25':(1.0763395,69),
                  'best-groups':(1.0635738,128)}
        scores = {k:metrics(40006, kl, 28307+h) for k,(kl,h) in second.items()}
        self.assertEqual(min(final, key=lambda tag:t._rank(tag,scores,final)), 'best-groups')
        for tag in ('dp1-attention-0.5', 'parent'):
            self.assertFalse(t.better(scores[tag], scores['parent']))

    def test_partial_comparison_reuses_only_identical_inputs_and_sealed_scores(self):
        job = NS(state={}, save=Mock())
        documents = [dict(label="ko", ids=[1,2,3])]
        identity = dict(parent='a', teacher='b', weights={'k':'x'})
        plans = {'parent': {}, 'dp1': {'k':'H'}}
        pending = []

        def score(reader, job, rows, todo, load, commit):
            pending.append(set(todo))
            for tag in todo:
                commit(tag, metrics(2, .125, 1))
                if len(pending) == 1:
                    raise InterruptedError

        def run():
            return t.compare(job, None, documents, plans, None, identity, "screen", score)

        with self.assertRaises(InterruptedError):
            run()
        job.state = json.loads(json.dumps(job.state))
        run()
        run()
        self.assertEqual(pending, [set(plans), {'dp1'}])
        job.state["kl_trials"]["screen"]["scores"]["parent"]["kl_divergence"] = .1
        run()
        self.assertEqual(pending[-1], {'parent'})
        for obj, k in ((identity,'teacher'), (identity,'parent'), (identity['weights'],'k'),
                       (plans['dp1'],'k'), (documents[0]['ids'],0)):
            obj[k] = 7
            run()
        self.assertEqual(pending[3:], [set(plans)]*5)


def spec(key, fmt):
    size = 1 if fmt == 'L' else 2
    return NS(name=fmt), (2,4), 4, size, 2*size


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        file = root/'reference.bin'
        file.write_bytes(b'teacher')
        from heretic.quant_gemma import HEAD
        self.reader = NS(names={'a':'first','b':'second'}, store=NS(
            entries={HEAD:NS(shape=(262144,2), file=file)}, signature='source'),
            tensors={'first':NS(n_bytes=2,tensor_type=NS(name='L')),
                     'second':NS(n_bytes=4,tensor_type=NS(name='H'))})
        rows = docs()
        hashes = dict(SELECTION=t._digest(rows))
        state = dict(benchmark_hashes=hashes, benchmark_recipe=t.BENCHMARK,
                     slot='a', digest='parent', identity=dict(signature='source'),
                     adjacent_cache={'a|H':[0,4,t._sha(b'abcd')], 'b|L':[4,2,t._sha(b'ef')]})
        self.job = NS(folder=root, state=state, path=lambda path:root/path,
                      benchmark=(dict(SELECTION=rows,REPORT=object()),hashes),
                      save=lambda *args,**kw:state.update(kw))

    def test_integrated_optimizer_resume_and_winner(self):
        from heretic import quant_adjacent, quant_kl
        current = dict(a='L',b='H')
        groups = dict.fromkeys(current, 'attention')
        plan = dict(a='H',b='L')
        saved = dict(logits=[[0,2],[0,2]], history=[dict(step=1,seconds=1)])
        self.job.state['kl_adjacent'] = dict(complete=True, optimizers=[saved],
            signature=quant_adjacent.fingerprint([plan],current,labels=groups))
        path = self.job.path('options.bin')
        path.write_bytes(b'abcdef')
        seen = []

        def score(reader, job, rows, todo, load, commit):
            n = sum(len(r['ids'])-1 for r in rows)
            seen.append(set(todo))
            for tag, moves in todo.items():
                for key, fmt in moves.items():
                    self.assertEqual(load(key,fmt).kind.name, fmt)
                commit(tag, metrics(n, .75 if moves else .8, n-3))

        def run():
            with (patch.object(quant_adjacent, 'neighborhoods', return_value=[plan]),
                  patch.object(quant_adjacent, 'spec', spec),
                  patch.object(quant_kl, 'ModelKL', side_effect=AssertionError("retrained")),
                  patch.object(t, 'enabled', return_value=True),
                  patch('heretic.quant_kl_probe.score_plans',score)):
                chosen, selected, report = quant_kl._adjacent(
                    self.reader, [], current, set(), 'IQ3_S', self.job, 0, groups=groups)
                self.assertEqual(chosen, plan)
                self.assertEqual(set(selected), set(plan))
                self.assertEqual(report['probe_winner'], 'dp1')
                json.dumps(report)

        run()
        run()
        self.assertEqual(len(seen), 2)
        self.job.path('reference.bin').write_bytes(b'changed')
        run()
        self.assertEqual(len(seen), 4)
        path.write_bytes(b'abcdeX')
        with self.assertRaisesRegex(ValueError, 'checksum'):
            run()

    def test_recovery_independent_of_overwritten_scratch_slot(self):
        from heretic.quant_block import Packed
        raw = np.frombuffer(bytearray(b'abcd'),dtype=np.uint8)
        old = NS(data=raw,tensor_type=NS(name='H'),n_bytes=4)
        data = np.frombuffer(b'ef',dtype=np.uint8)
        cache = NS(entries=self.job.state['adjacent_cache'], encode=Mock(
            return_value=Packed(data, NS(name='L'), (2,4), 4)))
        with patch.object(t,'_prior_tensors', return_value=[{'first':old}]):
            values,_ = t._packed(self.job,self.reader,cache,[('a','H'),('b','L')],spec=spec)
            cache.encode.assert_called_once_with('b','L')
            raw.fill(0)
            self.assertEqual(values['a','H'].data.tobytes(), b'abcd')
            self.assertEqual(values['b','L'].data.tobytes(), b'ef')
            cache.encode.return_value.data = np.zeros(2,dtype=np.uint8)
            with self.assertRaisesRegex(ValueError, 'differs'):
                t._packed(self.job,self.reader,cache,[('b','L')],spec=spec)

    def test_gguf_export_preserves_unselected_weights_and_checks_final_bytes(self):
        def tensor(name, fmt, payload):
            return NS(name=name, tensor_type=NS(name=fmt), n_bytes=len(payload), shape=(2,4),
                      data=np.frombuffer(payload,dtype=np.uint8))

        before = [tensor('a','L',b'aa'),tensor('b','H',b'bbbb'),tensor('head','H',b'head')]
        after = [tensor('a','H',b'abcd'),tensor('b','L',b'ef'),before[-1]]
        changes = {v.name:NS(kind=v.tensor_type,data=v.data) for v in after[:2]}
        parent, out = NS(tensors=before), NS(tensors=after,flush=Mock())
        dense = NS(gguf=NS(GGUFReader=lambda f,mode:f))
        with patch.dict(sys.modules, dense31=dense):
            audit = t.verify_export(parent,out,changes)
            self.assertEqual(audit['unchanged'], 1)
            self.assertEqual(audit['bytes_delta'], 0)
            after[-1] = tensor('head','H',b'xxxx')
            with self.assertRaisesRegex(ValueError,'Unselected'):
                t.verify_export(parent,out,changes)
            after[0] = tensor('a','H',b'xxxx')
            with self.assertRaisesRegex(ValueError,'scored weight'):
                t.verify_export(parent,out,changes)
