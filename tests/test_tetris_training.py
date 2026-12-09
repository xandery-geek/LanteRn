import unittest
from types import SimpleNamespace

import torch
from datasets import Dataset as HFDataset, Image as HFImage
from PIL import Image
from transformers import Qwen2_5_VLConfig, Qwen2_5_VLForConditionalGeneration, TrainerState

from src.datasets.sft_tetris_data import SFTTetrisDataset
from src.train import configure_llm, configure_vision_tower
from src.trainer.sft_trainer import LatentUtilityCallback


class TetrisTrainingTests(unittest.TestCase):
    def test_language_training_keeps_vision_frozen(self):
        config = Qwen2_5_VLConfig(
            hidden_size=64, intermediate_size=128, num_hidden_layers=1,
            num_attention_heads=4, num_key_value_heads=2, vocab_size=128,
            vision_config={"depth": 1, "hidden_size": 32, "intermediate_size": 64,
                           "out_hidden_size": 64, "num_heads": 4},
        )
        model = Qwen2_5_VLForConditionalGeneration(config)
        configure_vision_tower(model, freeze_vision_tower=True, freeze_merger=True)
        configure_llm(model, freeze_llm=False)
        self.assertTrue(all(not p.requires_grad for p in model.visual.parameters()))
        self.assertTrue(all(p.requires_grad for p in model.model.language_model.parameters()))
        self.assertTrue(model.lm_head.weight.requires_grad)

    def test_hf_images_are_used_without_original_author_paths(self):
        row = {"question": "Choose the rotation", "answer": "b",
               "image": Image.new("RGB", (28, 28), "red"),
               "intermediate_image": Image.new("RGB", (28, 28), "blue"),
               "reasoning_traces": {"answer": "b", "pre_visual_text_think": "Rotate.",
                   "post_visual_text_think": ["", "Matches.", "", ""],
                   "text_think": "Option b.", "intermediate_img_path": "/unavailable/strip.png"}}
        data = HFDataset.from_list([row]).cast_column("image", HFImage()).cast_column("intermediate_image", HFImage())
        dataset = SFTTetrisDataset(data_path=None, processor=None, dataset=data)
        sample = dataset[0]
        self.assertEqual(len(dataset), 1)
        self.assertEqual(sample[0]["content"][1]["image"].getpixel((0, 0)), (255, 0, 0))
        self.assertEqual(sample[2]["content"][0]["image"].getpixel((0, 0)), (0, 0, 255))
        self.assertIn("<answer> b</answer>", sample[1]["content"][0]["text"])

    def test_utility_callback_covers_all_conditions_on_one_rank(self):
        class RecordingCallback(LatentUtilityCallback):
            def _run_condition(self, model, dataloader, use_gt, perturbation, **kwargs):
                seen.append((use_gt, perturbation))
                return 0.5, 1.0, [], [], []

        seen = []
        processor = SimpleNamespace(tokenizer=SimpleNamespace(padding_side="right"))
        callback = RecordingCallback([0], lambda batch, processor: batch, processor)
        state = TrainerState()
        callback.on_evaluate(None, state, None, model=torch.nn.Linear(1, 1))
        self.assertEqual(seen, [(True, None), (False, None), (True, "zeros"), (True, "random")])
        self.assertEqual(processor.tokenizer.padding_side, "right")
        self.assertIn("latent_utility/own", state.log_history[-1])


if __name__ == "__main__":
    unittest.main()
