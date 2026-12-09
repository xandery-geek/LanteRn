import tempfile
import unittest

import torch
from transformers import Trainer, TrainingArguments

from src.trainer.sft_trainer import FinalEvaluationCallback


class FinalEvaluationTests(unittest.TestCase):
    def test_final_step_evaluates_all_samples_once(self):
        class RegressionModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = torch.nn.Linear(1, 1)
                self.evaluated = []

            def forward(self, input_ids, labels):
                if not self.training:
                    self.evaluated.extend(input_ids.flatten().tolist())
                logits = self.linear(input_ids)
                return {"loss": torch.nn.functional.mse_loss(logits, labels), "logits": logits}

        dataset = [
            {"input_ids": torch.tensor([float(i)]), "labels": torch.tensor([float(i)])}
            for i in range(5)
        ]
        for max_steps, expected_steps in ((3, [2, 3]), (4, [2, 4])):
            with self.subTest(max_steps=max_steps), tempfile.TemporaryDirectory() as output_dir:
                model = RegressionModel()
                trainer = Trainer(
                    model=model,
                    args=TrainingArguments(
                        output_dir=output_dir, use_cpu=True, max_steps=max_steps,
                        per_device_train_batch_size=2, per_device_eval_batch_size=2,
                        eval_strategy="steps", eval_steps=2, save_strategy="no",
                        report_to=[], disable_tqdm=True, dataloader_pin_memory=False,
                    ),
                    train_dataset=dataset,
                    eval_dataset=dataset,
                    callbacks=[FinalEvaluationCallback()],
                )
                trainer.train()
                actual_steps = [entry["step"] for entry in trainer.state.log_history if "eval_loss" in entry]
                self.assertEqual(actual_steps, expected_steps)
                self.assertEqual(model.evaluated, list(range(5)) * len(expected_steps))


if __name__ == "__main__":
    unittest.main()
