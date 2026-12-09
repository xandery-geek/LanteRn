import json
import tempfile
import unittest
from functools import partial
from pathlib import Path

import torch
import yaml
from peft import PeftModel
from safetensors.torch import load_file
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import (
    LogitsProcessor, Qwen2TokenizerFast, Qwen2VLImageProcessor, Qwen2_5_VLConfig,
    Qwen2_5_VLForConditionalGeneration, Qwen2_5_VLProcessor, Qwen2VLVideoProcessor,
    TrainingArguments,
)

from src.lantern_generate.generate import generate
from src.models import load_model
from src.train import set_latent_tokens
from src.trainer.sft_trainer import LantErnSFTrainer


class OneLatentBlock(LogitsProcessor):
    def __init__(self, start_id):
        self.start_id = start_id

    def __call__(self, input_ids, scores):
        token = self.start_id if input_ids.shape[1] == 2 else 2
        scores.fill_(-torch.inf)
        scores[:, token] = 0
        return scores


class LoraTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        vocab = {f'token_{i}': i for i in range(32)}
        tokenizer = Qwen2TokenizerFast(
            tokenizer_object=Tokenizer(WordLevel(vocab, unk_token='token_0')),
            unk_token='token_0', pad_token='token_0', bos_token='token_1', eos_token='token_2',
        )
        processor = Qwen2_5_VLProcessor(
            tokenizer=tokenizer, image_processor=Qwen2VLImageProcessor(),
            video_processor=Qwen2VLVideoProcessor(),
        )
        config = Qwen2_5_VLConfig(
            text_config={
                'vocab_size': len(tokenizer), 'hidden_size': 32, 'intermediate_size': 64,
                'num_hidden_layers': 1, 'num_attention_heads': 2, 'num_key_value_heads': 2,
                'rope_scaling': {'rope_type': 'default', 'mrope_section': [2, 3, 3]},
            },
            vision_config={
                'depth': 1, 'hidden_size': 32, 'intermediate_size': 64, 'num_heads': 2,
                'out_hidden_size': 32, 'patch_size': 2, 'spatial_merge_size': 1,
                'temporal_patch_size': 1,
            },
            image_token_id=15, video_token_id=16, vision_start_token_id=13, vision_end_token_id=14,
            bos_token_id=1, eos_token_id=2, pad_token_id=0, tie_word_embeddings=True,
        )
        base_path = self.root / 'base'
        Qwen2_5_VLForConditionalGeneration(config).save_pretrained(base_path)
        processor.save_pretrained(base_path)
        self.model, self.processor = load_model(base_path, compute_dtype=torch.float32)
        set_latent_tokens(self.processor, self.model, 8)
        self.lora_config = yaml.safe_load(Path('configs/tetris_sft_2gpu_lora.yaml').read_text())['lora']
        self.lora_config.update(r=2, lora_alpha=4)

    def wrap(self):
        from src.models.lora import apply_lora
        self.model = apply_lora(self.model, self.processor, self.lora_config)

    def batch(self):
        p = self.processor
        ids = torch.tensor([[1, 13] + [15] * 8 + [14, 3, p.lvr_start_id]
                            + [p.lvr_sep_id] * 8 + [p.lvr_end_id, 4, 2]])
        labels = ids.clone()
        labels[:, :12] = -100
        labels[ids == p.lvr_sep_id] = -100
        return dict(input_ids=ids, labels=labels, attention_mask=torch.ones_like(ids),
                    pixel_values=torch.randn(8, 12), image_grid_thw=torch.tensor([[1, 2, 4]]),
                    latent_values=torch.randn(8, 12), latent_grid_thw=torch.tensor([[1, 2, 4]]))

    def trainer(self):
        return LantErnSFTrainer(
            model=self.model, processing_class=self.processor, gamma=0.05,
            args=TrainingArguments(output_dir=str(self.root / 'out'), use_cpu=True, report_to=[]),
        )

    def test_lora_configuration_and_gradients(self):
        ids = [self.processor.lvr_start_id, self.processor.lvr_sep_id, self.processor.lvr_end_id]
        before = self.model.get_input_embeddings().weight[ids].detach().clone()
        self.wrap()
        self.assertIsInstance(self.model, PeftModel)
        params = dict(self.model.named_parameters())
        for name, param in params.items():
            self.assertEqual(param.requires_grad, 'lora_' in name or 'trainable_tokens_delta' in name, name)
            if param.requires_grad:
                self.assertTrue(torch.isfinite(param).all(), name)
            if 'lora_B' in name:
                self.assertEqual(param.count_nonzero().item(), 0, name)
        token_params = [p for n, p in params.items() if 'trainable_tokens_delta' in n]
        self.assertEqual(len(token_params), 1)
        torch.testing.assert_close(token_params[0], before)
        self.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
        trainer = self.trainer()
        loss = trainer.compute_loss(self.model, self.batch())
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        for scope in ('language_model', 'visual.blocks', 'visual.merger'):
            grads = [p.grad for n, p in params.items() if scope in n and 'lora_B' in n]
            self.assertTrue(grads)
            self.assertTrue(all(g is not None and torch.isfinite(g).all() for g in grads), scope)
            self.assertGreater(sum(g.abs().sum().item() for g in grads), 0, scope)
        self.assertTrue((token_params[0].grad[[0, 2]].abs().sum(dim=-1) > 0).all())
        torch.optim.SGD((p for p in params.values() if p.requires_grad), lr=0.01).step()
        torch.testing.assert_close(self.model.get_input_embeddings().weight[ids], self.model.lm_head.weight[ids])

    def test_adapter_checkpoint_round_trip(self):
        self.wrap()
        trainer = self.trainer()
        batch = self.batch()
        trainer.compute_loss(self.model, batch).backward()
        torch.optim.SGD((p for p in self.model.parameters() if p.requires_grad), lr=0.01).step()
        self.model.eval()
        with torch.no_grad():
            expected = self.model(**batch).logits
        checkpoint = self.root / 'checkpoint'
        trainer.save_model(str(checkpoint))
        weights = load_file(checkpoint / 'adapter_model.safetensors')
        self.assertTrue(any('merger' in k and 'lora_B' in k for k in weights))
        self.assertTrue(any('trainable_tokens_delta' in k for k in weights))
        self.assertFalse(any('base_layer.weight' in k for k in weights))
        self.assertEqual(json.loads((checkpoint / 'adapter_config.json').read_text())['base_model_name_or_path'], str(self.root / 'base'))
        loaded, processor = load_model(checkpoint, compute_dtype=torch.float32)
        self.assertIsInstance(loaded, PeftModel)
        set_latent_tokens(processor, loaded, 8)
        self.assertEqual(loaded.config.lvr_start_id, processor.lvr_start_id)
        self.assertEqual(loaded.config.latent_size, 8)
        loaded.eval()
        with torch.no_grad():
            torch.testing.assert_close(loaded(**batch).logits, expected)
            loaded.to(dtype=torch.bfloat16)
            result = loaded.generate(
                input_ids=torch.tensor([[1, 3]]), attention_mask=torch.ones(1, 2, dtype=torch.long),
                custom_generate=partial(generate), logits_processor=[OneLatentBlock(processor.lvr_start_id)],
                max_new_tokens=12, do_sample=False, use_cache=True, return_dict_in_generate=True,
            )
        self.assertEqual(len(result.latent_embeds[0]), 8)
        self.assertEqual(result.sequences[0, -1].item(), 2)


if __name__ == '__main__':
    unittest.main()
