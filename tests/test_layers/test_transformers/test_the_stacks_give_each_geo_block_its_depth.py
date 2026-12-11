"""Completion fix 9.2 (plan-2026-12-11T133644-321957aa, D-029): a stack of
``TransformerLayer`` blocks with ``normalization_position='geo'`` gives block ``i`` the
index ``i``.

``GeoNorm`` decays its step with the layer index (harmonic: ``1 / (k + 1)``). The
``TransformerLayer`` passes its ``call`` argument ``layer_idx`` to both GeoNorms of the
block. ``TextEncoder``, ``VisionEncoder``, ``TextDecoder`` and
``HierarchicalReasoningModule`` called every block without it, so every block stepped at
``k = 0`` (the largest step) and each GeoNorm logged "no layer_idx" once: six warnings at
depth 3, measured at e84b5271d. ``BERT`` and ``DistilBERT`` already passed ``i``.

The probe is a spy on ``GeoNorm._resolve_layer_idx`` (the one place the call-time index
is read, before the constructor value and the default 0), mapped to a block through the
identity of the block's two norm layers. The non-geo control spies on
``TransformerLayer.call`` and checks the index stays ``None``, which keeps a
depth-dependent attention (``differential``) at the index 0 it always got in these
stacks, so no non-geo output moves.
"""

import functools
import logging

import numpy as np
import pytest

from dl_techniques.layers.norms.geo_norm import GeoNorm
from dl_techniques.layers.reasoning.hrm_reasoning_module import HierarchicalReasoningModule
from dl_techniques.layers.transformers.text_decoder import TextDecoder
from dl_techniques.layers.transformers.text_encoder import TextEncoder
from dl_techniques.layers.transformers.transformer import TransformerLayer
from dl_techniques.layers.transformers.vision_encoder import VisionEncoder

DEPTH = 3


def _text_encoder(position, attention_type="multi_head"):
    stack = TextEncoder(
        vocab_size=64, embed_dim=32, depth=DEPTH, num_heads=4, max_seq_len=16,
        attention_type=attention_type, normalization_position=position,
        use_cls_token=False, output_mode="none",
    )
    ids = np.random.RandomState(0).randint(1, 50, (2, 6))
    return stack, stack.transformer_layers, lambda: stack(ids, training=False)


def _vision_encoder(position, attention_type="multi_head"):
    stack = VisionEncoder(
        img_size=16, patch_size=8, embed_dim=32, depth=DEPTH, num_heads=4,
        attention_type=attention_type, normalization_position=position,
        output_mode="none",
    )
    image = np.random.RandomState(0).randn(2, 16, 16, 3).astype("float32")
    return stack, stack.transformer_layers, lambda: stack(image, training=False)


def _text_decoder(position, attention_type="multi_head"):
    stack = TextDecoder(
        vocab_size=64, embed_dim=32, depth=DEPTH, num_heads=4, max_seq_len=16,
        attention_type=attention_type, normalization_position=position,
    )
    ids = np.random.RandomState(0).randint(1, 50, (2, 6))
    return stack, stack.decoder_layers, lambda: stack(ids, training=False)


def _reasoning_module(position, attention_type="multi_head"):
    stack = HierarchicalReasoningModule(
        num_layers=DEPTH, embed_dim=32, num_heads=4, attention_type=attention_type,
        normalization_position=position,
    )
    rng = np.random.RandomState(0)
    pair = [rng.randn(2, 6, 32).astype("float32"), rng.randn(2, 6, 32).astype("float32")]
    return stack, stack.blocks, lambda: stack(pair, training=False)


STACKS = {
    "TextEncoder": _text_encoder,
    "VisionEncoder": _vision_encoder,
    "TextDecoder": _text_decoder,
    "HierarchicalReasoningModule": _reasoning_module,
}


@pytest.fixture
def geo_spy(monkeypatch):
    """Record ``(id(norm), call-time layer_idx)`` for every GeoNorm call."""
    seen = []
    original = GeoNorm._resolve_layer_idx

    def spy(self, layer_idx):
        seen.append((id(self), layer_idx))
        return original(self, layer_idx)

    monkeypatch.setattr(GeoNorm, "_resolve_layer_idx", spy)
    return seen


@pytest.fixture
def block_call_spy(monkeypatch):
    """Record the ``layer_idx`` each ``TransformerLayer.call`` receives."""
    seen = []
    original = TransformerLayer.call

    @functools.wraps(original)
    def spy(self, *args, **kwargs):
        seen.append((id(self), kwargs.get("layer_idx")))
        return original(self, *args, **kwargs)

    monkeypatch.setattr(TransformerLayer, "call", spy)
    return seen


@pytest.mark.parametrize("name", sorted(STACKS))
class TestGeoBlocksGetTheirOwnDepth:
    def test_block_i_geonorms_receive_index_i(self, name, geo_spy):
        stack, blocks, run = STACKS[name]("geo")
        run()
        owner = {}
        for i, block in enumerate(blocks):
            owner[id(block.attention_norm)] = i
            owner[id(block.output_norm)] = i
        assert len(geo_spy) == 2 * DEPTH, "each of the 2 GeoNorms per block is called once"
        received = sorted((owner[norm_id], idx) for norm_id, idx in geo_spy)
        assert received == [(i, i) for i in range(DEPTH) for _ in range(2)]

    def test_no_geonorm_warns_about_a_missing_index(self, name, caplog):
        _, _, run = STACKS[name]("geo")
        with caplog.at_level(logging.WARNING, logger="dl"):
            run()
        assert [r.getMessage() for r in caplog.records if "no layer_idx" in r.getMessage()] == []

    def test_the_depth_moves_the_output_off_the_all_k0_result(self, name, monkeypatch):
        """Measured, not only spied: with every call forced to k = 0 (the old behaviour)
        the output differs from the indexed run, so the index reaches the numbers."""
        stack, _, run = STACKS[name]("geo")
        indexed = np.asarray(run())
        original = GeoNorm._resolve_layer_idx
        monkeypatch.setattr(
            GeoNorm, "_resolve_layer_idx", lambda self, layer_idx: original(self, 0))
        flat = np.asarray(run())
        assert float(np.max(np.abs(indexed - flat))) > 1e-4, "vacuous: indexed equals all-k0"


@pytest.mark.parametrize("name", sorted(STACKS))
@pytest.mark.parametrize("position", ["pre", "post"])
class TestNonGeoStacksAreUnchanged:
    def test_blocks_are_called_without_an_index(self, name, position, block_call_spy):
        """``differential`` attention reads the call index; leaving it ``None`` keeps the
        index 0 these stacks always gave it, so non-geo outputs are bit-identical."""
        _, blocks, run = STACKS[name](position, attention_type="differential")
        run()
        assert len(block_call_spy) == DEPTH
        assert [idx for _, idx in block_call_spy] == [None] * DEPTH


# ---------------------------------------------------------------------------
# Completion fix 9.3 (plan-2026-12-11T133644-321957aa/D-030): stacks and blocks that
# document 'pre' and 'post' only refuse 'geo' at construction instead of running every
# GeoNorm at k = 0.
# ---------------------------------------------------------------------------

def _vit(position):
    from dl_techniques.models.vision.vit.model import ViT
    return ViT(input_shape=(32, 32, 3), num_classes=3, scale="pico", patch_size=8,
               normalization_position=position)


def _vit_siglip(position):
    from dl_techniques.models.vision.vit_siglip.model import SigLIPVisionTransformer
    return SigLIPVisionTransformer(input_shape=(32, 32, 3), num_classes=3, scale="tiny",
                                   patch_size=8, normalization_position=position)


def _vit_hmlp(position):
    from dl_techniques.models.vision.vit_hmlp.model import ViTHMLP
    return ViTHMLP(input_shape=(32, 32, 3), num_classes=3, scale="tiny", patch_size=8,
                   normalization_position=position)


def _eomt(position):
    from dl_techniques.layers.transformers.eomt_transformer import EomtTransformer
    return EomtTransformer(hidden_size=32, num_heads=4, normalization_position=position)


def _fastvlm_block(position):
    from dl_techniques.models.vision_language.fastvlm.components import AttentionBlockVLM
    return AttentionBlockVLM(dim=32, num_heads=4, normalization_position=position)


PRE_POST_ONLY = {
    "ViT": _vit,
    "SigLIPVisionTransformer": _vit_siglip,
    "ViTHMLP": _vit_hmlp,
    "EomtTransformer": _eomt,
    "AttentionBlockVLM": _fastvlm_block,
}


@pytest.mark.parametrize("name", sorted(PRE_POST_ONLY))
class TestPrePostOnlyStacksRefuseGeo:
    def test_geo_is_refused_at_construction(self, name):
        with pytest.raises(ValueError, match=r"normalization_position must be one of "
                                             r"\('pre', 'post'\), got 'geo'"):
            PRE_POST_ONLY[name]("geo")

    def test_the_refusal_names_the_class(self, name):
        with pytest.raises(ValueError, match=name):
            PRE_POST_ONLY[name]("geo")

    @pytest.mark.parametrize("position", ["pre", "post"])
    def test_pre_and_post_still_construct(self, name, position):
        assert PRE_POST_ONLY[name](position).normalization_position == position
