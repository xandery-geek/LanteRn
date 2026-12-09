import json
import tempfile
import unittest
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from transformers import BatchEncoding, LogitsProcessor, Qwen2_5_VLConfig, Qwen2_5_VLForConditionalGeneration

from src.lantern_generate.generate import generate
from src.models.qwen2_5VL.forward import qwen2_5_mixed_modality_forward_lantern


class TinyLantern(Qwen2_5_VLForConditionalGeneration):
    forward = qwen2_5_mixed_modality_forward_lantern


class OneLatentBlock(LogitsProcessor):
    def __call__(self, input_ids, scores):
        token = 10 if input_ids.shape[1] == 2 else 2
        scores.fill_(-torch.inf)
        scores[:, token] = 0
        return scores


class PreliminaryTest(unittest.TestCase):
    @torch.inference_mode()
    def test_prefix_prediction_recording_and_replay(self):
        torch.manual_seed(7)
        config = Qwen2_5_VLConfig(
            text_config={
                "vocab_size": 32, "hidden_size": 32, "intermediate_size": 64,
                "num_hidden_layers": 1, "num_attention_heads": 2, "num_key_value_heads": 2,
                "rope_scaling": {"rope_type": "default", "mrope_section": [2, 3, 3]},
            },
            vision_config={
                "depth": 1, "hidden_size": 32, "intermediate_size": 64, "num_heads": 2,
                "out_hidden_size": 32, "patch_size": 2, "spatial_merge_size": 1,
                "temporal_patch_size": 1,
            },
            image_token_id=15, video_token_id=16, vision_start_token_id=13, vision_end_token_id=14,
            bos_token_id=1, eos_token_id=2, pad_token_id=0,
            latent_size=8, lvr_start_id=10, lvr_sep_id=11, lvr_end_id=12,
        )
        model = TinyLantern(config).to(dtype=torch.bfloat16).eval()

        def run(**kwargs):
            model.rope_deltas = None
            return model.generate(
                input_ids=torch.tensor([[1, 3]]), attention_mask=torch.ones(1, 2, dtype=torch.long),
                custom_generate=partial(generate, **kwargs), logits_processor=[OneLatentBlock()],
                max_new_tokens=12, do_sample=False, use_cache=True, return_dict_in_generate=True,
            )

        baseline = run()
        fr = run(record_latent_predictions=True)
        self.assertTrue(torch.equal(baseline.sequences, fr.sequences))
        fr_z = torch.stack(fr.latent_embeds[0])
        torch.testing.assert_close(torch.stack(fr.predicted_latents[0]), fr_z, rtol=0, atol=0)
        oracle = torch.randn(1, 8, 32, dtype=torch.bfloat16)
        tf = run(gt_latent_embeds=oracle, oracle_prefix_length=8, record_latent_predictions=True)
        torch.testing.assert_close(torch.stack(tf.latent_embeds[0]), oracle[0], rtol=0, atol=0)
        torch.testing.assert_close(tf.predicted_latents[0][0], fr.predicted_latents[0][0], rtol=0, atol=0)
        self.assertFalse(torch.equal(torch.stack(tf.predicted_latents[0]), oracle[0]))
        fresh = run(gt_latent_embeds=oracle, oracle_prefix_length=2, record_latent_predictions=True)
        torch.testing.assert_close(torch.stack(fresh.latent_embeds[0])[:2], oracle[0, :2], rtol=0, atol=0)
        torch.testing.assert_close(
            torch.stack(fresh.latent_embeds[0])[2:], torch.stack(fresh.predicted_latents[0])[2:], rtol=0, atol=0,
        )
        zero = run(gt_latent_embeds=oracle, oracle_prefix_length=0)
        replay = run(gt_latent_embeds=fr_z.unsqueeze(0))
        for out in (zero, replay):
            self.assertTrue(torch.equal(out.sequences, fr.sequences))
            torch.testing.assert_close(torch.stack(out.latent_embeds[0]), fr_z, rtol=0, atol=0)
        plain_model = Qwen2_5_VLForConditionalGeneration(config).to(dtype=torch.bfloat16).eval()
        plain = plain_model.generate(
            input_ids=torch.tensor([[1, 3]]), attention_mask=torch.ones(1, 2, dtype=torch.long),
            custom_generate=partial(generate, gt_latent_embeds=oracle), logits_processor=[OneLatentBlock()],
            max_new_tokens=12, do_sample=False, use_cache=True, return_dict_in_generate=True,
        )
        torch.testing.assert_close(torch.stack(plain.latent_embeds[0]), oracle[0], rtol=0, atol=0)

    def test_partial_failure_keeps_endpoints_and_failed_output(self):
        from src.preliminary.run import run_sample

        config = {"max_new_tokens": 20, "prefix_lengths": [0, 1, 8], "latent_atol": 0.001, "latent_rtol": 0.001}
        oracle = torch.ones(8, 2)
        complete = {
            "token_ids": torch.tensor([10] + [11] * 8 + [12, 2]),
            "predictions": oracle.clone(), "fed_latents": oracle.clone(),
        }
        incomplete = {"token_ids": torch.tensor([10, 11]), "predictions": oracle[:1], "fed_latents": oracle[:1]}
        model = SimpleNamespace(
            device="cpu", config=SimpleNamespace(latent_size=8, hidden_size=2, lvr_start_id=10, lvr_sep_id=11, lvr_end_id=12),
            generation_config=SimpleNamespace(eos_token_id=2),
        )
        processor = SimpleNamespace(decode=lambda *args, **kwargs: "<answer>a</answer>")
        prepared = (BatchEncoding({"input_ids": torch.tensor([[1, 3]])}), {})
        record, tensors = {"answer": "a", "groups": {}}, {}
        with (
            patch("src.preliminary.run.prepare_sample", return_value=prepared),
            patch("src.preliminary.run.apply_latent_compression", return_value=oracle.unsqueeze(0)),
            patch("src.preliminary.run.rollout", side_effect=[complete, complete, incomplete]),
            patch("src.preliminary.run.replay_answer", return_value=complete),
        ):
            with self.assertRaises(ValueError):
                run_sample(model, processor, {}, config, record, tensors)
        self.assertTrue(record["groups"]["fresh_8"]["correct"])
        self.assertTrue(record["groups"]["cached_8"]["correct"])
        self.assertEqual(record["rollouts"]["fresh_1"]["token_ids"], [10, 11])

    def test_paired_statistics_and_retrieval_ties(self):
        from src.preliminary.analyze import analyze, bootstrap_mean, latent_errors, retrieval_ranks

        oracle = torch.tensor([[[1.0, 0.0]], [[1.0, 0.0]], [[0.0, 1.0]]])
        cosine, nmse = latent_errors(oracle, oracle)
        torch.testing.assert_close(cosine, torch.zeros(3, 1))
        torch.testing.assert_close(nmse, torch.zeros(3, 1))
        ranks = retrieval_ranks(oracle, oracle, torch.arange(3))
        self.assertEqual(ranks[:, 0].tolist(), [1, 2, 1])
        interval = bootstrap_mean([1.0, 1.0, 1.0], n_bootstrap=20, seed=42)
        self.assertEqual(interval, {"mean": 1.0, "low": 1.0, "high": 1.0, "n": 3})
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "samples").mkdir()
            manifest = {
                "sample_ids": [0, 1, 2], "subset": True, "retrieval_tie_rule": "sample_id",
                "config": {"bootstrap_samples": 20, "seed": 42, "prefix_lengths": [0, 2, 8]},
            }
            (root / "manifest.json").write_text(json.dumps(manifest))
            records = []
            for i in range(3):
                tensor = oracle[i].repeat(8, 1)
                torch.save({name: tensor for name in ("oracle", "fr", "tf", "fresh_2")}, root / "samples" / f"{i}.pt")
                groups = {name: {"correct": True, "parse_failed": False, "truncated": False} for name in (
                    "fr_original", "fr", "tf", "oracle", "fresh_0", "cached_0",
                    "fresh_2", "cached_2", "fresh_8", "cached_8",
                )}
                records.append({"sample_id": i, "status": "ok", "checks_passed": True, "groups": groups})
            (root / "results.jsonl").write_text("\n".join(json.dumps(r) for r in records))
            summary = analyze(root)
            self.assertEqual(summary["n_paired_valid"], 3)
            self.assertEqual(summary["replay"]["tf_minus_fr"]["mean"], 0.0)
            self.assertEqual(summary["replay"]["recovery"]["n"], 0)
            self.assertEqual(len(list((root / "figures").glob("*.png"))), 3)
            self.assertTrue((root / "summary.json").is_file())


if __name__ == "__main__":
    unittest.main()
