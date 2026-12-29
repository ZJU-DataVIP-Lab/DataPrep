# -*- coding: utf-8 -*-
"""Offline unit tests for ZeroDC Detection and Correction modules."""
import json
import os
import sys
import tempfile
import unittest
import numpy as np
import pandas as pd

current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, "../../.."))
dataprep_dir = os.path.abspath(os.path.join(current_dir, "../.."))
for p in (dataprep_dir, project_root):
    if p not in sys.path:
        sys.path.insert(0, p)

try:
    from dataprep.tabular.detection.ZeroDC import ZeroDC as DetectionZeroDC
    import dataprep.tabular.detection.ZeroDC_modules as det_mo
    from dataprep.tabular.correction.ZeroDC import ZeroDC as CorrectionZeroDC
    import dataprep.tabular.correction.ZeroDC_modules as cor_mo
except ModuleNotFoundError:
    from tabular.detection.ZeroDC import ZeroDC as DetectionZeroDC
    import tabular.detection.ZeroDC_modules as det_mo
    from tabular.correction.ZeroDC import ZeroDC as CorrectionZeroDC
    import tabular.correction.ZeroDC_modules as cor_mo


def _hash_embedder(texts):
    """Deterministic lightweight 16-dim char-trigram hash embedder for offline unit tests."""
    out = np.zeros((len(texts), 16), dtype=np.float32)
    for idx, t in enumerate(texts):
        s = str(t)
        for ch_i, ch in enumerate(s):
            bucket = (ord(ch) * 31 + ch_i * 7) % 16
            out[idx, bucket] += 1.0
        if np.linalg.norm(out[idx]) < 1e-8:
            out[idx, 0] = 1.0
    return out


class TestZeroDCDetectionOfficialParity(unittest.TestCase):
    """Parity tests covering official `YangChen32768/ZeroDC/test_detection.py`."""

    def test_double_escaped_rule_newlines_are_normalized(self):
        escaped_code = (
            r"def fun1(df):\n"
            r"    return df['value'].astype(str).str.contains('x', na=False)"
        )
        response = f"```json\n{json.dumps({'fun1': escaped_code})}\n```"
        rules = det_mo.parse_rule_response(response)
        self.assertIn("\n", rules["fun1"])
        frame = pd.DataFrame({"value": ["clean", "x-error"]})
        result = det_mo.run_dynamic_checker(rules["fun1"], frame, "value.fun1")
        self.assertEqual([False, True], result.tolist())

    def test_rule_name_must_match_json_key_and_strip_think_tags(self):
        bad_resp = json.dumps({"fun1": "def wrong_name(df):\n    return []"})
        with self.assertRaisesRegex(ValueError, "Could not parse valid rules"):
            det_mo.parse_rule_response(bad_resp)

        think_resp = (
            "<think>Reasoning about structural markers...</think>\n"
            + json.dumps({"fun1": "def fun1(df):\n    return df['v'].astype(str).str.contains('%', regex=False, na=False)"})
        )
        rules = det_mo.parse_rule_response(think_resp)
        self.assertIn("fun1", rules)

    def test_metrics_use_boolean_complements(self):
        metrics = det_mo.calculate_detection_metrics(
            prediction=[0, 1, 0, 1],
            ground_truth=[0, 1, 1, 0],
        )
        self.assertEqual(
            {"TP": 1, "FP": 1, "TN": 1, "FN": 1},
            {key: metrics[key] for key in ("TP", "FP", "TN", "FN")},
        )
        self.assertEqual(0.5, metrics["f1"])

    def test_kmeans_caps_clusters_at_distinct_embeddings(self):
        embeddings = np.ones((3, 1, 4), dtype=np.float32)
        outliers, centers = det_mo.cluster_by_cell_sample_kmeans(embeddings, 0)
        self.assertEqual(1, len(outliers))
        self.assertEqual(1, len(centers))

    def test_rule_set_evaluation_combines_rules(self):
        rules = {
            "fun1": "def fun1(df):\n    return df['value'].eq('a')",
            "fun2": "def fun2(df):\n    return df['value'].eq('b')",
        }
        frame = pd.DataFrame({"value": ["a", "b", "c"]})
        evaluation = det_mo.evaluate_rule_set(rules, frame, "value")
        self.assertEqual((2, 3), evaluation["single_rule"].shape)
        self.assertEqual([True, True, False], evaluation["total_rule"].tolist())

    def test_active_sampling_diverse_and_suspicious_clean(self):
        df = pd.DataFrame({"code": ["100", "200", "300", "40x0", "5xx5", "600"]})
        emb, _ = det_mo.CellEmbeddingEncoder(custom_embedder=_hash_embedder).embed_table(df)
        div = det_mo.select_diverse_indices([0, 1, 2, 3, 4, 5], [0], df, emb, 0, "code", 2)
        self.assertEqual(len(div), 2)
        self.assertNotIn(0, div)
        susp = det_mo.select_suspicious_clean_indices([1, 2, 3, 4, 5], [0], df, emb, 0, 1)
        self.assertEqual(len(susp), 1)
        self.assertIn(susp[0], [3, 4])


class TestZeroDCDetectionAndCorrectionEndToEnd(unittest.TestCase):
    """End-to-end offline pipeline tests for DetectionZeroDC and CorrectionZeroDC."""

    def setUp(self):
        self.clean_df = pd.DataFrame(
            {
                "ounces": ["12", "16", "12", "16", "12", "16", "24", "32", "12", "16"],
                "zip": ["10001", "10001", "10001", "90001", "90001", "90001", "10001", "90001", "10001", "90001"],
                "city": ["NYC", "NYC", "NYC", "LA", "LA", "LA", "NYC", "LA", "NYC", "LA"],
                "note": ["ok", "ok", "ok", "ok", "ok", "fine", "ok", "ok", "fine", "ok"],
            }
        )
        self.dirty_df = pd.DataFrame(
            {
                "ounces": ["12 oz", "16", "12 oz", "16", "12", "16", "24 oz", "32 oz", "12", "16"],
                "zip": ["10001", "10001", "10001", "90001", "90001", "90001", "10001", "90001", "10001", "90001"],
                "city": ["NYC", "WRONG_CITY", "NYC", "LA", "BAD_CITY", "LA", "NYC", "ERR_CITY", "NYC", "LA"],
                "note": ["ok", "ok", "ok", "ok", "ok", "typo_val", "ok", "ok", "typo_val", "ok"],
            }
        )

    def _mock_llm(self, system_prompt: str, human_prompt: str) -> str:
        # 1. Detection initial rule generation & rule updates
        if "Target column: ounces" in human_prompt:
            return json.dumps(
                {"fun1": "def fun1(df):\n    return df['ounces'].astype(str).str.contains('oz', regex=False, na=False)"}
            )
        if "Target column: city" in human_prompt:
            return json.dumps(
                {"fun1": "def fun1(df):\n    return df['city'].astype(str).str.contains('_', regex=False, na=False)"}
            )
        if "Target column: note" in human_prompt:
            return json.dumps(
                {"fun1": "def fun1(df):\n    return df['note'].astype(str).str.contains('typo', regex=False, na=False)"}
            )
        if "Target column: zip" in human_prompt:
            return "{}"

        # 2. Auto-CoT generation
        if "And here are the dirty values you are supposed to repair:" in human_prompt:
            if 'Erroneous Value: {"ounces":' in human_prompt:
                return json.dumps(
                    [
                        {
                            "chain_of_thought_for_correction": "Strip trailing ' oz' unit suffix.",
                            "error_type": "Formatting Issue",
                        }
                        for _ in range(4)
                    ]
                )
            if 'Erroneous Value: {"city":' in human_prompt:
                return json.dumps(
                    [
                        {
                            "chain_of_thought_for_correction": "zip determines city uniquely.",
                            "error_type": "Violation of Functional Dependency",
                        }
                        for _ in range(4)
                    ]
                )
            return json.dumps(
                [
                    {
                        "chain_of_thought_for_correction": "Replace typo_val with fine.",
                        "error_type": "Typo",
                    }
                ]
            )

        # 3. Repair code generation for Formatting Issue (`ounces`)
        if "def correct(erroneous_value):" in system_prompt:
            return (
                "```python\n"
                "def correct(erroneous_value):\n"
                "    return re.sub(r'\\s*oz$', '', str(erroneous_value))\n"
                "```"
            )

        # 4. Functional Dependency generation for `city`
        if "functional_dependency" in system_prompt:
            if "city:" in system_prompt:
                return json.dumps(
                    {
                        "chain_of_thought": "zip uniquely determines city.",
                        "functional_dependency": "zip -> city",
                    }
                )
            return json.dumps({"chain_of_thought": "none", "functional_dependency": "None -> note"})

        # 5. Direct cell LLM4EC fallback for `note`
        if '"note": "typo_val"' in human_prompt:
            return json.dumps(
                {
                    "Chain_of_thought_for_correction": "Repair typo_val to fine.",
                    "Correction": {"note": "fine"},
                }
            )
        return json.dumps({"chain_of_thought_for_correction": "noop", "correction": {}})

    def test_detection_zerodc_and_save_load(self):
        detector = DetectionZeroDC(
            embedding_model=_hash_embedder,
            llm_callable=self._mock_llm,
            feedback_rounds=2,
            clean_df=self.clean_df,
            max_workers=2,
        )
        with self.assertRaises(RuntimeError):
            detector.predict(self.dirty_df)

        mask = detector.train_and_predict(self.dirty_df)
        self.assertEqual(mask.shape, self.dirty_df.shape)
        metrics = detector.evaluate(clean_data=self.clean_df)
        self.assertAlmostEqual(metrics["f1"], 1.0, places=6)

        with tempfile.TemporaryDirectory() as tmpdir:
            model_path = os.path.join(tmpdir, "zerodc_det.pkl")
            detector.embedding_model = None
            detector.llm_callable = None
            detector.save_model(model_path)
            loaded = DetectionZeroDC.load_model(model_path)
            new_dirty = pd.DataFrame(
                {
                    "ounces": ["12 oz", "16"],
                    "zip": ["10001", "90001"],
                    "city": ["NYC", "BAD_VAL"],
                    "note": ["ok", "ok"],
                }
            )
            new_mask = loaded.predict(new_dirty)
            self.assertEqual(new_mask["ounces"].tolist(), [True, False])
            self.assertEqual(new_mask["city"].tolist(), [False, True])

    def test_coupled_detection_to_correction_pipeline(self):
        # Notice self.dirty_df has NO 'index' column — verifies fix for KeyError: 'index'
        detector = DetectionZeroDC(
            embedding_model=_hash_embedder,
            llm_callable=self._mock_llm,
            feedback_rounds=1,
            clean_df=self.clean_df,
            max_workers=2,
        )
        detector.train_and_predict(self.dirty_df)

        corrector = CorrectionZeroDC(
            detector=detector,
            embedding_model=_hash_embedder,
            llm_callable=self._mock_llm,
            use_faiss=False,
            max_workers=2,
        )
        repaired_df = corrector.train_and_predict(self.dirty_df)
        self.assertEqual(repaired_df.shape, self.clean_df.shape)
        self.assertIn("ounces", corrector.codes_)
        self.assertIn("city", corrector.fds_)

        metrics = corrector.evaluate(clean_data=self.clean_df)
        self.assertAlmostEqual(metrics["precision"], 1.0, places=6)
        self.assertAlmostEqual(metrics["recall"], 1.0, places=6)
        self.assertAlmostEqual(metrics["f1"], 1.0, places=6)


if __name__ == "__main__":
    unittest.main()
