import unittest
from unittest.mock import patch

import torch.nn as nn

import models


INIT_CLASSES = (
    nn.Linear,
    nn.LayerNorm,
    nn.BatchNorm2d,
    nn.SyncBatchNorm,
    nn.Conv1d,
    nn.Conv2d,
    nn.ConvTranspose1d,
    nn.ConvTranspose2d,
)


class ModelInitializationTests(unittest.TestCase):
    def setUp(self):
        self.reset_parameters = {clz: clz.reset_parameters for clz in INIT_CLASSES}

    def tearDown(self):
        for clz, reset_parameter in self.reset_parameters.items():
            clz.reset_parameters = reset_parameter

    def assert_initializers_restored(self):
        for clz, reset_parameter in self.reset_parameters.items():
            with self.subTest(module=clz.__name__):
                self.assertIs(clz.reset_parameters, reset_parameter)

    def test_build_vae_var_restores_builtin_initializers(self):
        models.build_vae_var(
            device="cpu",
            patch_nums=(1, 2),
            V=16,
            Cvae=4,
            ch=32,
            num_classes=2,
            depth=1,
            flash_if_available=False,
            fused_if_available=False,
        )

        self.assert_initializers_restored()

    def test_build_vae_var_restores_initializers_after_failure(self):
        with patch.object(
            models, "VQVAE", side_effect=RuntimeError("construction failed")
        ):
            with self.assertRaisesRegex(RuntimeError, "construction failed"):
                models.build_vae_var(device="cpu")

        self.assert_initializers_restored()


if __name__ == "__main__":
    unittest.main()
