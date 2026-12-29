# -*- coding: utf-8 -*-
"""Offline unit tests for ForestED modules and BaseEstimator wrapper (original logic + bug fixes)."""

import json
import os
import shutil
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
    from dataprep.tabular.detection.ForestED import ForestED
    import dataprep.tabular.detection.ForestED_modules as mo
except ModuleNotFoundError:
    from tabular.detection.ForestED import ForestED
    import tabular.detection.ForestED_modules as mo


def _build_synthetic_table(n_rows: int = 40):
    """Build deterministic table with format, range, typo, and FD errors."""
    clean_rows = []
    for i in range(n_rows):
        if i % 2 == 0:
            clean_rows.append(
                {"zip": "10001", "city": "NewYork", "age": "30", "code": "AA-10"}
            )
        else:
            clean_rows.append(
                {"zip": "90001", "city": "LosAngeles", "age": "35", "code": "BB-20"}
            )
    clean_df = pd.DataFrame(clean_rows)
    dirty_df = clean_df.copy()

    dirty_df.loc[1, "age"] = "-5"
    dirty_df.loc[8, "age"] = "999"
    dirty_df.loc[3, "code"] = "BAD_CODE"
    dirty_df.loc[10, "code"] = "12345"
    dirty_df.loc[4, "city"] = "NewYoxk"
    dirty_df.loc[15, "city"] = "LosAnxeles"
    dirty_df.loc[6, "zip"] = "10x01"

    return dirty_df, clean_df


def _mock_llm_inducer(prompt: str):
    """Deterministic mock LLM returning original ForestED `nodes` + `sample_labels` JSON."""
    marker = "Sample rows:\n"
    sample_labels = []
    if marker in prompt:
        after = prompt[prompt.find(marker) + len(marker) :]
        arr_start = after.find("[")
        arr_end = after.find("\n\nImportant:")
        if arr_start != -1 and arr_end > arr_start:
            try:
                rows = json.loads(after[arr_start:arr_end].strip())
                for r_idx, row in enumerate(rows):
                    # zip
                    bad_zip = not str(row["zip"]).isdigit() or len(str(row["zip"])) != 5
                    sample_labels.append(
                        {
                            "row_id": r_idx,
                            "column": "zip",
                            "is_error": bad_zip,
                            "path": ["check_zip", "leaf_error"]
                            if bad_zip
                            else [
                                "check_zip",
                                "check_age_range",
                                "gnn_zip_city_fd",
                                "check_code_pattern",
                                "leaf_ok",
                            ],
                        }
                    )
                    # age
                    try:
                        ag = int(row["age"])
                        bad_age = ag < 0 or ag > 120
                    except ValueError:
                        bad_age = True
                    sample_labels.append(
                        {
                            "row_id": r_idx,
                            "column": "age",
                            "is_error": bad_age,
                            "path": ["check_zip", "check_age_range", "leaf_error"]
                            if bad_age
                            else [
                                "check_zip",
                                "check_age_range",
                                "gnn_zip_city_fd",
                                "check_code_pattern",
                                "leaf_ok",
                            ],
                        }
                    )
                    # city (routed via GNN true_child when city is corrupted)
                    bad_city = row["city"] not in ("NewYork", "LosAngeles")
                    sample_labels.append(
                        {
                            "row_id": r_idx,
                            "column": "city",
                            "is_error": bad_city,
                            "path": [
                                "check_zip",
                                "check_age_range",
                                "gnn_zip_city_fd",
                                "check_city_canonical",
                                "leaf_error",
                            ]
                            if bad_city
                            else [
                                "check_zip",
                                "check_age_range",
                                "gnn_zip_city_fd",
                                "check_code_pattern",
                                "leaf_ok",
                            ],
                        }
                    )
                    # code
                    bad_code = "-" not in str(row["code"])
                    sample_labels.append(
                        {
                            "row_id": r_idx,
                            "column": "code",
                            "is_error": bad_code,
                            "path": [
                                "check_zip",
                                "check_age_range",
                                "gnn_zip_city_fd",
                                "check_code_pattern",
                                "leaf_error" if bad_code else "leaf_ok",
                            ],
                        }
                    )
            except Exception:
                pass

    response_obj = {
        "nodes": [
            {
                "node_id": "check_zip",
                "kind": "rule",
                "name": "check_zip_5digits",
                "code": (
                    "def rule_fn(row, col):\n"
                    "    if col != 'zip':\n"
                    "        return False\n"
                    "    v = str(row.get('zip', '')).strip()\n"
                    "    return not (v.isdigit() and len(v) == 5)"
                ),
                "true_child": "leaf_error",
                "false_child": "check_age_range",
            },
            {
                "node_id": "check_age_range",
                "kind": "rule",
                "name": "check_age_range",
                "code": (
                    "def rule_fn(row, col):\n"
                    "    if col != 'age':\n"
                    "        return False\n"
                    "    v = int(row.get('age', ''))\n"
                    "    return v < 0 or v > 120"
                ),
                "true_child": "leaf_error",
                "false_child": "gnn_zip_city_fd",
            },
            {
                "node_id": "gnn_zip_city_fd",
                "kind": "gnn",
                "name": "gnn_zip_city_fd",
                "true_child": "check_city_canonical",
                "false_child": "check_code_pattern",
            },
            {
                "node_id": "check_city_canonical",
                "kind": "rule",
                "name": "check_city_canonical",
                "code": (
                    "def rule_fn(row, col):\n"
                    "    if col != 'city':\n"
                    "        return False\n"
                    "    return str(row.get('city', '')) not in {'NewYork', 'LosAngeles'}"
                ),
                "true_child": "leaf_error",
                "false_child": "check_code_pattern",
            },
            {
                "node_id": "check_code_pattern",
                "kind": "rule",
                "name": "check_code_pattern",
                "code": (
                    "def rule_fn(row, col):\n"
                    "    if col != 'code':\n"
                    "        return False\n"
                    "    import re\n"
                    "    return re.fullmatch(r'[A-Z]{2}-\\d{2}', str(row.get('code', ''))) is None"
                ),
                "true_child": "leaf_error",
                "false_child": "leaf_ok",
            },
            {"node_id": "leaf_error", "kind": "leaf", "leaf_value": True},
            {"node_id": "leaf_ok", "kind": "leaf", "leaf_value": False},
        ],
        "sample_labels": sample_labels,
    }
    raw = f"<think>Analyzing catalog and samples...</think>\n```json\n{json.dumps(response_obj)}\n```"
    return raw, {"prompt": 400, "completion": 600, "total": 1000}


class TestForestEDModules(unittest.TestCase):
    """Test ForestED building blocks matching original algorithm + bug fixes."""

    def setUp(self):
        self.dirty_df, self.clean_df = _build_synthetic_table(40)
        self.tmp_dir = tempfile.mkdtemp(prefix="forested_unit_")

    def tearDown(self):
        if os.path.exists(self.tmp_dir):
            shutil.rmtree(self.tmp_dir)

    def test_original_catalog_schema_and_overflow_cap(self):
        big_df = pd.DataFrame(
            {
                "city": [f"City_{i % 500}" for i in range(6000)],
                "amount": [str(i * 1.5) if i % 10 != 0 else "N/A" for i in range(6000)],
            }
        )
        full_cat = mo.build_full_data_catalog(big_df, max_catalog_samples=50)
        prompt_cat = mo.to_prompt_catalog_columns(full_cat)
        self.assertEqual(prompt_cat["city"].inferred_type, "category")
        self.assertLessEqual(len(prompt_cat["city"].domain), 50)
        # Default pandas read_csv treats "N/A" as NaN so `amount` remains numeric
        self.assertEqual(prompt_cat["amount"].inferred_type, "numeric")
        self.assertIsNotNone(prompt_cat["amount"].min_val)
        self.assertIsNotNone(prompt_cat["amount"].max_val)

    def test_gp_uncertainty_sampling_runs_cleanly_on_sparse_features(self):
        idx = mo.sample_by_gp_uncertainty(
            self.dirty_df, sample_frac=0.25, max_samples=12, min_samples=8, random_state=42
        )
        self.assertEqual(len(idx), 10)
        self.assertEqual(len(set(idx.tolist())), 10)

    def test_validate_tree_breaks_cycles_while_preserving_original_gnn_branches(self):
        raw_nodes = [
            {
                "node_id": "n_gnn",
                "kind": "gnn",
                "name": "gnn_fd",
                "true_child": "n_rule",
                "false_child": "n_rule",  # Preserved untouched as in original repo
            },
            {
                "node_id": "n_rule",
                "kind": "rule",
                "code": "def rule_fn(row, col): return False",
                "true_child": "n_gnn",  # Cycle back to n_gnn must be broken!
                "false_child": "missing_node",  # Dangling ID must be repaired!
            },
        ]
        repaired = mo.validate_and_repair_tree_specs(raw_nodes)
        gnn_spec = [s for s in repaired if s.node_id == "n_gnn"][0]
        self.assertEqual(gnn_spec.true_child, "n_rule")
        self.assertEqual(gnn_spec.false_child, "n_rule")
        tree = mo.InducedTree(tree_id=0, specs=repaired, gnn_models={})
        preds, _ = tree.predict_table(self.dirty_df)
        self.assertEqual(preds.shape, self.dirty_df.shape)

    def test_thread_safe_hash_embed_deterministic(self):
        v1 = mo.hash_embed_value("Alabama", dim=64)
        v2 = mo.hash_embed_value("Alabama", dim=64)
        self.assertEqual(v1.shape, (64,))
        self.assertTrue(np.array_equal(v1, v2))

    def test_safe_rule_compilation_catches_runtime_exceptions(self):
        fn = mo.compile_rule_function(
            "def rule_fn(row, col):\n    return int(row[col]) < 0"
        )
        self.assertIsNotNone(fn)
        self.assertTrue(fn({"age": "-5"}, "age"))
        self.assertFalse(fn({"age": "not_an_int"}, "age"))

    def test_extract_json_handles_think_tags_and_trailing_commas(self):
        raw = '<think>Step 1: check {braces}</think>\n```json\n{"nodes": [{"node_id": "a",}],}\n```'
        parsed = mo.extract_json_object(raw)
        self.assertEqual(parsed["nodes"][0]["node_id"], "a")

    def test_sample_labels_row_id_normalization_and_path_supervision(self):
        part_idx = [12, 25]
        cols = ["zip", "city"]
        parsed_js = {
            "sample_labels": [
                {"row_id": 0, "column": "zip", "is_error": False, "path": ["gnn_fd", "leaf_ok"]},
                {"row_id": 1, "column": "city", "is_error": True, "path": ["gnn_fd", "leaf_error"]},
            ]
        }
        labels, paths = mo.parse_llm_sample_annotations(parsed_js, part_idx, cols)
        self.assertEqual(labels[(12, 0)], 0)
        self.assertEqual(labels[(25, 1)], 1)
        specs = mo.validate_and_repair_tree_specs(
            [
                {"node_id": "gnn_fd", "kind": "gnn", "true_child": "leaf_error", "false_child": "leaf_ok"},
                {"node_id": "leaf_error", "kind": "leaf", "leaf_value": True},
                {"node_id": "leaf_ok", "kind": "leaf", "leaf_value": False},
            ]
        )
        sup = mo.derive_gnn_supervision_labels(specs, {}, self.dirty_df, labels, paths)
        self.assertEqual(sup["gnn_fd"][(12, 0)], 0)
        self.assertEqual(sup["gnn_fd"][(25, 1)], 1)

    def test_dawid_skene_em_downweights_unreliable_tree(self):
        rng = np.random.default_rng(7)
        true_mask = (rng.random((50, 6)) < 0.15).astype(np.int8)
        t1 = true_mask.copy()
        t2 = true_mask.copy()
        t2[0, 0] = 1 - t2[0, 0]
        t3 = true_mask.copy()
        t3[1, 1] = 1 - t3[1, 1]
        t_noisy = (rng.random((50, 6)) < 0.5).astype(np.int8)

        res = mo.run_em_consensus([t1, t2, t3, t_noisy], strategy="dawid_skene", tol=0.01)
        self.assertTrue(np.array_equal(res.consensus_mask.astype(np.int8), true_mask))
        self.assertGreater(res.tree_reliabilities[0], res.tree_reliabilities[3])


class TestForestEDEstimator(unittest.TestCase):
    """Test end-to-end ForestED BaseEstimator API, explainability, and serialization."""

    def setUp(self):
        self.dirty_df, self.clean_df = _build_synthetic_table(40)
        self.tmp_dir = tempfile.mkdtemp(prefix="forested_est_")

    def tearDown(self):
        if os.path.exists(self.tmp_dir):
            shutil.rmtree(self.tmp_dir)

    def test_end_to_end_train_predict_evaluate_explain_and_save(self):
        detector = ForestED(
            n_trees=3,
            partition_size=8,
            gnn_epochs=10,
            consensus_strategy="dawid_skene",
            pred_model="gnn",
            llm_callable=_mock_llm_inducer,
            result_dir=os.path.join(self.tmp_dir, "results"),
            save_results=True,
            random_state=42,
        )

        mask = detector.train_and_predict(self.dirty_df)
        self.assertEqual(mask.shape, self.dirty_df.shape)
        self.assertEqual(mask.dtypes.unique().tolist(), [np.dtype("bool")])

        metrics = detector.evaluate(clean_data=self.clean_df)
        self.assertGreaterEqual(metrics["f1"], 0.70)
        self.assertEqual(metrics["n_trees"], 3)
        self.assertEqual(metrics["total_tokens"], 3000)

        proba = detector.predict_proba()
        self.assertEqual(proba.shape, self.dirty_df.shape)
        self.assertGreater(float(proba.loc[1, "age"]), 0.5)

        exp = detector.explain_cell(1, "age")
        self.assertTrue(exp["is_error"])
        self.assertEqual(len(exp["tree_explanations"]), 3)

        self.assertTrue(os.path.isfile(os.path.join(self.tmp_dir, "results/catalog.json")))
        self.assertTrue(os.path.isfile(os.path.join(self.tmp_dir, "results/worker_reliability.csv")))

        model_path = os.path.join(self.tmp_dir, "forested_model.pkl")
        detector.save_model(model_path)
        loaded = ForestED.load_model(model_path)

        new_dirty = self.clean_df.iloc[:10].copy()
        new_dirty.loc[2, "age"] = "-99"
        new_dirty.loc[5, "code"] = "WRONG"
        oos_mask = loaded.predict(new_dirty)
        self.assertTrue(bool(oos_mask.loc[2, "age"]))
        self.assertTrue(bool(oos_mask.loc[5, "code"]))
        self.assertFalse(bool(oos_mask.loc[0, "age"]))


if __name__ == "__main__":
    unittest.main()
