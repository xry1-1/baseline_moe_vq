from pathlib import Path
import sys
import unittest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


class BaseConfigTests(unittest.TestCase):
    def test_reference_base_geometry_and_small_vvm_modules(self):
        from base_experiment import CONFIG, model_settings

        model = model_settings(CONFIG)
        t5 = model['transformer_config']
        self.assertEqual((t5['d_model'], t5['d_ff'], t5['d_kv'], t5['num_layers'],
                          t5['num_heads'], t5['feed_forward_proj']),
                         (768, 3072, 64, 12, 12, 'gated-gelu'))
        self.assertEqual((model['seq_len'], model['patch_len'], model['patch_stride_len']), (512, 8, 8))
        self.assertEqual((model['vq_codebook_size'], model['vq_latent_dim']), (256, 64))
        self.assertEqual((model['moe_num_experts'], model['moe_top_k']), (8, 2))
        self.assertEqual((model['vq_loss_coef'], model['vq_commitment_cost'],
                          model['moe_aux_loss_coef'], model['mask_ratio']), (1.0, 0.25, 0.01, 0.3))
        self.assertTrue(model['use_vq'] and model['use_moe'] and model['randomly_initialize_backbone'])
        self.assertFalse(model['enable_gradient_checkpointing'])

    def test_same_cosine_spans_both_epochs(self):
        from base_experiment import learning_rate

        rates = [learning_rate(update, 8) for update in range(8)]
        self.assertAlmostEqual(rates[0], 1e-4)
        self.assertAlmostEqual(rates[-1], 1e-5)
        self.assertTrue(all(left > right for left, right in zip(rates, rates[1:])))
        self.assertLess(rates[4], rates[3])
