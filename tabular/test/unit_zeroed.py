"""Unit tests for the official-aligned ZeroED (dataprep/tabular/detection/ZeroED*.py).

No network, no LLM, no fastText binary: the LLM is stubbed by prompt type and
``ZeroED_modules.load_fasttext`` is replaced by a deterministic fake model.

Run:  python -m unittest dataprep.tabular.test.unit_zeroed   (from the project root)
"""
import os
import shutil
import sys
import tempfile
import unittest
import zlib
from unittest.mock import patch

import numpy as np
import pandas as pd

current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, '../../..'))
if project_root not in sys.path:
    sys.path.append(project_root)

from dataprep.tabular.detection.ZeroED import ZeroED  # noqa: E402
import dataprep.tabular.detection.ZeroED_modules as mo  # noqa: E402


# ----------------------------------------------------------------------------- fakes

class FakeFastText:
    """Deterministic stand-in for a reduced cc.en.300 model."""

    def __init__(self, dim):
        self.dim = dim

    def get_dimension(self):
        return self.dim

    def get_word_vector(self, s):
        rng = np.random.RandomState(zlib.crc32(str(s).encode()) & 0xFFFFFFFF)
        return rng.rand(self.dim).astype(np.float32)


def fake_load_fasttext(path, dim):
    return FakeFastText(dim)


CLEAN_FUNCS = (
    "```python\n"
    "def is_clean_numeric(row, attr):\n"
    "    v = row[attr]\n"
    "    return v.isdigit() and int(v) < 100\n"
    "def is_clean_not_missing(row, attr):\n"
    "    return row[attr] != 'nan'\n"
    "def is_clean_broken(row, attr):\n"
    "    return row['no_such_column'] == 1\n"
    "```"
)


def make_fake_llm(dirty_values):
    """LLM stub keyed on prompt type; flags values in ``dirty_values`` as errors."""
    calls = []

    def fake(prompt, api_key, model_name, base_url, api_use=True):
        calls.append(prompt)
        if 'has_error_in_' in prompt:
            attr = prompt.split('has_error_in_', 1)[1].split('_value', 1)[0]
            block = prompt.split("along with related attribute values:\n'", 1)[1].rsplit("'\nProvide", 1)[0]
            entries = []
            for line in block.strip().split('\n'):
                own = line.split(f'"{attr}":"', 1)[1].split('"', 1)[0]
                flag = 'true' if own in dirty_values else 'false'
                esc = line.replace('"', '\\"')
                entries.append('{\n"value_row": "%s",\n"error_analysis": "x",\n"has_error_in_%s_value": %s\n}'
                               % (esc, attr, flag))
            return '```json\n{"column_name": "%s", "entries": [\n%s\n]}\n```' % (attr, ',\n'.join(entries))
        if 'judge functions' in prompt:
            return CLEAN_FUNCS
        if 'realistic errors' in prompt:
            tpl = prompt.split("Reason: 'Error type1: Specific reason', ", 1)[1].split(']\n', 1)[0]
            row = eval(tpl)  # noqa: S307 - our own prompt template
            attr = [k for k, v in row.items() if v == 'error_value_1'][0]
            out = []
            for j in range(3):
                r = {k: f'v{j}' for k in row}
                r[attr] = f'9{j}9{j}'
                out.append(f"['{attr}', '9{j}9{j}', Reason: 'Outlier: too large', {r}]")
            return '\n'.join(out)
        if 'distr_analysis_' in prompt:
            return ("```python\ndef distr_analysis_top(dirty_csv, attr_name):\n"
                    "    return str(dirty_csv[attr_name].value_counts().head(2).to_dict())\n```")
        return 'guideline text'

    fake.calls = calls
    return fake


# ----------------------------------------------------------------------------- module-level tests

class TestFunctionHandling(unittest.TestCase):

    def test_extract_func_splits_multiple_functions(self):
        clean, dirty = mo.extract_func(CLEAN_FUNCS + "\n```python\ndef is_dirty_x(row, attr):\n    return 1\n```")
        self.assertEqual(len(clean), 3)
        self.assertEqual(len(dirty), 1)
        self.assertTrue(all(f.startswith('def is_clean') for f in clean))

    def test_extract_func_without_trailing_newline(self):
        clean, _ = mo.extract_func("```python\ndef is_clean_a(row, attr):\n    return True```")
        self.assertEqual(len(clean), 1)

    def test_handle_func_exec_semantics(self):
        clean, _ = mo.extract_func(CLEAN_FUNCS)
        numeric, missing, broken = clean
        self.assertEqual(mo.handle_func_exec(numeric, {'age': '25'}, 'age'), 1)
        self.assertEqual(mo.handle_func_exec(numeric, {'age': '150'}, 'age'), 0)
        self.assertEqual(mo.handle_func_exec(missing, {'age': 'nan'}, 'age'), 0)
        self.assertEqual(mo.handle_func_exec(broken, {'age': '25'}, 'age'), -1)   # runtime error
        self.assertEqual(mo.handle_func_exec("def is_clean_bad(:\n  pass\n", {'age': '1'}, 'age'), -1)

    def test_function_does_not_mutate_input(self):
        code = "def is_clean_mut(row, attr):\n    row[attr] = 'changed'\n    return True\n"
        val = {'a': 'orig'}
        mo.handle_func_exec(code, val, 'a')
        self.assertEqual(val['a'], 'orig')


class TestRelatedAttrs(unittest.TestCase):

    def test_nmi_edge_cases(self):
        const = pd.Series(['x'] * 4)
        var = pd.Series(['1', '2', '3', '4'])
        self.assertEqual(mo.cal_nmi(const, const), 1.0)
        self.assertEqual(mo.cal_nmi(const, var), 0.0)
        # official mixes nats (MI) and bits (entropy): identical columns give ln(2)
        self.assertAlmostEqual(mo.cal_nmi(var, var.copy()), np.log(2))
        self.assertGreater(mo.cal_nmi(var, var.copy()), mo.cal_nmi(var, pd.Series(list('aabb'))))

    def test_top_k_and_disabled(self):
        df = pd.DataFrame({'A': list('1234'), 'B': list('1234'), 'C': list('xxyy')})
        rel = mo.compute_related_attrs(df, rel_top=1)
        self.assertEqual(rel['A'], ['B'])
        self.assertEqual(rel['B'], ['A'])
        self.assertEqual(mo.compute_related_attrs(df, 2, enabled=False), {'A': [], 'B': [], 'C': []})


class TestPatternsAndClustering(unittest.TestCase):

    def test_str_agg_levels(self):
        pats = mo.str_agg('AB-12')
        self.assertEqual(pats[0], 'AB-12')
        self.assertEqual(len(pats), 4)
        self.assertEqual(mo.L2_str_agg('ab12'), '\\L-2\\D[2]')

    def test_label_ratio(self):
        self.assertAlmostEqual(mo.parse_label_ratio('5%'), 0.05)
        self.assertAlmostEqual(mo.parse_label_ratio(0.1), 0.1)

    def _feat(self):
        df = mo.to_str_frame(pd.DataFrame({'a': [str(i % 7) for i in range(40)],
                                           'b': [str(i % 3) for i in range(40)]}))
        rel = {'a': ['b'], 'b': ['a']}
        feat = mo.build_cluster_features(df, 'a', rel, {'a': [], 'b': []}, mo.VecCache(FakeFastText(2)))
        return df, feat

    def test_cluster_features_shape_and_scale(self):
        df, feat = self._feat()
        # 1 co-occurrence col + 4 pattern cols + 2 * fastText(dim=2)
        self.assertEqual(feat.shape, (40, 1 + 4 + 4))
        self.assertTrue((feat >= 0).all() and (feat <= 1 + 1e-9).all())

    def test_every_method_gives_aligned_partition(self):
        df, feat = self._feat()
        for method in ('random', 'kmeans', 'agglomerative', 'dbscan'):
            centers, clusters = mo.run_clustering(feat, df, 'a', ['b'], 0.25, method)
            self.assertEqual(len(centers), len(clusters), method)
            for c, members in zip(centers, clusters):
                self.assertIn(c, members, method)
            covered = sorted(i for m in clusters for i in m)
            self.assertEqual(covered, list(range(40)), method)
            if method != 'dbscan':
                # capped by the number of distinct (a, b) tuples (= 21) and by 25% of rows (= 10)
                self.assertEqual(len(centers), 10, method)


class TestParsing(unittest.TestCase):

    def test_parse_error_check_response(self):
        resp = ('```json\n{"column_name": "age", "entries": [\n'
                '{"value_row": "{\\"age\\":\\"150\\",\\"name\\":\\"C\\"}", "error_analysis": "too old",\n'
                ' "has_error_in_age_value": true},\n'
                '{"value_row": "{\\"age\\":\\"25\\",\\"name\\":\\"A\\"}", "error_analysis": "ok",\n'
                ' "has_error_in_age_value": false}\n]}\n```')
        wrong, right = mo.parse_error_check_response(resp, 'age')
        self.assertIn(mo._norm_row('{"age":"150","name":"C"}'), wrong)
        self.assertIn(mo._norm_row('{"age":"25","name":"A"}'), right)
        self.assertNotIn(mo._norm_row('{"age":"25","name":"A"}'), wrong)

    def test_conflicting_labels_resolve_to_clean(self):
        e = '{"value_row": "{\\"age\\":\\"7\\"}", "has_error_in_age_value": %s}'
        wrong, _ = mo.parse_error_check_response(e % 'true' + '\n' + e % 'false', 'age')
        self.assertEqual(wrong, set())

    def test_template_true_false_is_not_a_label(self):
        # the old implementation flagged anything containing "has_error" and "true"
        wrong, right = mo.parse_error_check_response('"has_error_in_age_value": true/false', 'age')
        self.assertEqual((wrong, right), (set(), set()))

    def test_extract_err_info(self):
        text = ("['age', '200', Reason: 'Outlier: too large', {'age': '200', 'name': 'Z'}]\n"
                "garbage line\n"
                "['age', '', Reason: 'Missing', {'name': 'Y'}]\n"
                "['age', 'x', Reason: 'Bad', {'age': 'x'}]")
        rows = mo.extract_err_info(text, 'age', ['age', 'name'])
        self.assertEqual(rows, [{'age': '200', 'name': 'Z'}, {'age': '', 'name': 'Y'}])

    def test_error_check_prompt_has_template_keys(self):
        p = mo.error_check_prompt('{"age":"1","name":"A"}', 'age')
        self.assertIn("'age': 'age_example_val_1'", p)
        self.assertIn('has_error_in_age_value', p)


class TestFilterFuncsAndLabels(unittest.TestCase):

    def test_three_stage_filter(self):
        df = mo.to_str_frame(pd.DataFrame({'age': ['25', '30', 'nan', 'x', '20', '40']}))
        funcs, _ = mo.extract_func(CLEAN_FUNCS)
        always_false = "def is_clean_never(row, attr):\n    return False\n"
        funcs = funcs + [always_false]
        clean_rows = [0, 1, 2, 4, 5]           # row 2 ('nan') wrongly propagated as clean
        center_labels = {0: 0, 3: 1}
        kept, refined = mo.filter_funcs_and_labels(df, 'age', [], funcs, clean_rows, center_labels, 0.6)
        names = [f.split('(')[0][4:] for f in kept]
        self.assertEqual(sorted(names), ['is_clean_not_missing', 'is_clean_numeric'])
        self.assertNotIn(2, refined)            # fails both kept functions -> label dropped
        self.assertEqual(sorted(refined), [0, 1, 4, 5])

    def test_half_pass_keeps_label(self):
        # official rule drops a clean label only if pass rate < 0.5
        df = mo.to_str_frame(pd.DataFrame({'age': ['25', '30', '150', '20']}))
        funcs, _ = mo.extract_func(CLEAN_FUNCS)
        _, refined = mo.filter_funcs_and_labels(df, 'age', [], funcs[:2], [0, 1, 2, 3], {0: 0}, 0.6)
        self.assertIn(2, refined)

    def test_no_functions_keeps_clean_labels(self):
        df = mo.to_str_frame(pd.DataFrame({'age': ['1', '2']}))
        kept, refined = mo.filter_funcs_and_labels(df, 'age', [], [], [0, 1], {0: 0}, 0.6)
        self.assertEqual((kept, refined), ([], [0, 1]))


class TestToStrFrame(unittest.TestCase):

    def test_missing_and_index(self):
        df = pd.DataFrame({'a': [1, None, ''], 'b': ['x', np.nan, 'z']}, index=[10, 11, 12])
        out = mo.to_str_frame(df)
        self.assertEqual(list(out.index), [0, 1, 2])
        self.assertEqual(out['a'].tolist(), ['1', 'nan', 'nan'])
        self.assertEqual(out['b'].tolist(), ['x', 'nan', 'z'])


# ----------------------------------------------------------------------------- end-to-end

class TestZeroEDFlow(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix='unit_zeroed_')
        self.cwd = os.getcwd()
        os.chdir(self.tmp)                      # BaseEstimator writes ./temp
        n = 60
        ages = [str(20 + i % 40) for i in range(n)]
        for i in (5, 17, 33, 48):
            ages[i] = '150'
        ages[22] = 'nan'
        self.df = pd.DataFrame({
            'age': ages,
            'name': [f'P{i % 12}' for i in range(n)],
            'city': [['A', 'B', 'C'][i % 3] for i in range(n)],
        }, index=range(100, 100 + n))           # non-default index must be preserved
        self.fake = make_fake_llm({'150', 'nan'})
        self.patches = [patch.object(mo, 'get_ans_from_llm', self.fake),
                        patch.object(mo, 'load_fasttext', fake_load_fasttext)]
        for p in self.patches:
            p.start()

    def tearDown(self):
        for p in self.patches:
            p.stop()
        os.chdir(self.cwd)
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _detector(self, **kw):
        base = dict(api_key='EMPTY', model_name='fake', base_url='http://unused',
                    result_dir=os.path.join(self.tmp, 'res'), n_method='20%', max_workers=2,
                    mlp_max_iter=300)
        base.update(kw)
        return ZeroED(**base)

    def test_train_and_predict_end_to_end(self):
        det = self._detector(n_method='100%')   # every row is a center -> deterministic labels
        pred = det.train_and_predict(self.df)

        self.assertTrue(det.is_trained_)
        self.assertEqual(pred.shape, self.df.shape)
        self.assertEqual(list(pred.index), list(self.df.index))
        self.assertEqual(list(pred.columns), list(self.df.columns))
        self.assertEqual(pred.dtypes.unique().tolist(), [np.dtype(bool)])

        # broken function filtered out, the two valid ones kept for 'age'
        self.assertEqual(len(det.generated_funcs['age']), 2)
        # related attrs computed with rel_top=2 and used
        self.assertEqual(len(det.related_attrs_['age']), 2)
        # every LLM stage was exercised
        joined = '\n'.join(self.fake.calls)
        for marker in ('distr_analysis_', 'comprehensive and expert guide', 'has_error_in_age_value',
                       'Guidelines:', 'realistic errors', 'Compare the differences'):
            self.assertIn(marker, joined)
        # with these labels the 'age' detector should find the injected errors
        self.assertTrue(pred.loc[[105, 117, 133, 148], 'age'].all())
        self.assertGreaterEqual(int(pred['age'].sum()), 4)
        # artifacts written like the official pipeline
        for sub in ('error_checking', 'funcs', 'funcs_pre', 'guide', 'err_gen', 'distri_analys'):
            self.assertTrue(os.listdir(os.path.join(self.tmp, 'res', sub)), sub)

    def test_label_ratio_controls_llm_labeling_volume(self):
        det = self._detector(n_method='10%', distri_analysis=False, guide_use=False,
                             err_gen_use=False, pre_func_use=False)
        det.train(self.df)
        label_prompts = [c for c in self.fake.calls if 'has_error_in_age_value' in c]
        self.assertEqual(len(label_prompts), 1)
        n_rows = label_prompts[0].split("along with related attribute values:\n'", 1)[1] \
                                 .rsplit("'\nProvide", 1)[0].strip().count('\n') + 1
        self.assertEqual(n_rows, 6)            # 10% of 60 rows
        self.assertNotIn('Guidelines:', '\n'.join(self.fake.calls))

    def test_legacy_n_method_name_is_cluster_method(self):
        det = self._detector(n_method='kmeans')
        self.assertEqual(det.cluster_method, 'kmeans')
        self.assertEqual(det.n_method, '5%')

    def test_function_only_mode(self):
        det = self._detector(n_method='100%', local_model_use=False, distri_analysis=False, guide_use=False)
        pred = det.train_and_predict(self.df)
        self.assertTrue(pred.loc[[105, 117, 133, 148, 122], 'age'].all())
        self.assertFalse(pred.loc[100, 'age'])

    def test_constant_label_column(self):
        df = self.df.copy()
        df['const'] = 'same'
        det = self._detector(distri_analysis=False, guide_use=False, err_gen_use=False)
        pred = det.train_and_predict(df)
        self.assertEqual(det.local_models['const'], 0)
        self.assertFalse(pred['const'].any())

    def test_predict_not_trained(self):
        with self.assertRaises(RuntimeError):
            self._detector().predict(self.df)


if __name__ == '__main__':
    unittest.main()
