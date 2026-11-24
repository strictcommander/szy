"""检查二维专用前向的依赖、帧索引和完整批次，禁止误删跟踪所需几何解码。"""
from types import SimpleNamespace
import unittest

import torch

from mose3_correspondence_v42 import forward_correspondence


class TinyModel:
    def __init__(self, dictionary=False):
        self.calls = []
        self.dictionary = dictionary
        self.base = SimpleNamespace(image_mean=.25, image_std=.5,
                                    patch_start_idx=1, encoder=self.encoder)

    def encoder(self, images, is_training):
        self.calls.append(("encoder", is_training, tuple(images.shape)))
        self.normalized = images.clone()
        hidden = images.flatten(2).transpose(1, 2)
        return {"x_norm_patchtokens": hidden} if self.dictionary else hidden

    def _decode(self, hidden, count, height, width, query):
        self.calls.append(("decode", count, query))
        track = torch.cat([hidden[:, :1], hidden], dim=1)
        return track + 12, track, torch.zeros_like(track), torch.full((len(hidden),), query)

    def track_decoder(self, track, xpos, N, condition_idx):
        self.calls.append(("track_decoder", N))
        return track + condition_idx[:, None, None]

    def track_head(self, tokens, size):
        self.calls.append(("track_head", size))
        return tokens[0]

    def vis_head(self, tokens, size):
        self.calls.append(("vis_head", size))
        return tokens[0][..., 0]

    def _geometry_heads(self, *args):
        raise AssertionError("不得计算不用的几何输出头")

    def _rigidity_head(self, *args):
        raise AssertionError("不得计算不用的刚性输出头")


class CorrespondenceTests(unittest.TestCase):
    def test_preserves_complete_batch_and_query(self):
        model = TinyModel()
        imgs = torch.arange(2*3*3*2*2, dtype=torch.float32).reshape(2, 3, 3, 2, 2)/100
        result = forward_correspondence(model, imgs, 2)
        expected = ((imgs-.25)/.5).permute(0, 1, 3, 4, 2)+2
        self.assertTrue(torch.equal(result["tracks_pix_norm"], expected[..., :2]))
        self.assertTrue(torch.equal(result["visibility_logits"], expected[..., 0]))
        self.assertEqual(result["query_frame_idx"], 2)
        self.assertEqual([x[0] for x in model.calls],
                         ["encoder", "decode", "track_decoder", "track_head", "vis_head"])

    def test_encoder_dictionary_matches_tensor(self):
        imgs = torch.ones((1, 2, 3, 2, 2))
        left = forward_correspondence(TinyModel(False), imgs)
        right = forward_correspondence(TinyModel(True), imgs)
        self.assertTrue(torch.equal(left["tracks_pix_norm"], right["tracks_pix_norm"]))

    def test_invalid_query_fails_before_model(self):
        for query in (-1, 2, True, .5):
            model = TinyModel()
            with self.assertRaises(ValueError):
                forward_correspondence(model, torch.ones((1, 2, 3, 2, 2)), query)
            self.assertEqual(model.calls, [])

    def test_invalid_input_dimensions_fail(self):
        with self.assertRaises(ValueError):
            forward_correspondence(TinyModel(), torch.ones((2, 3, 2, 2)))

    def test_empty_or_non_rgb_batch_fails(self):
        for shape in ((0, 2, 3, 2, 2), (1, 2, 1, 2, 2), (1, 0, 3, 2, 2)):
            with self.assertRaises(ValueError):
                forward_correspondence(TinyModel(), torch.ones(shape))


if __name__ == "__main__":
    unittest.main()
