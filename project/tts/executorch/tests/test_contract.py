import numpy as np
import pytest
import torch

from voicelab_et.frontend import alignment, chunk_phonemes, token_ids
from voicelab_et.rolled_lstm import RolledBiLSTM
from voicelab_et.quant import Conv1dAs2d


def test_chunking_preserves_all_words_and_bounds_without_padding():
    phonemes = "hello wonderful world " * 40
    chunks = chunk_phonemes(phonemes, 32)
    assert " ".join(chunks).split() == phonemes.split()
    assert all(len(c) + 2 <= 32 for c in chunks)


def test_alignment_assigns_every_frame_once_and_rejects_oversize():
    a = alignment([1, 3, 2], 20)
    np.testing.assert_array_equal(a.sum(axis=1), np.ones((1, 6)))
    np.testing.assert_array_equal(a.sum(axis=2), [[1, 3, 2]])
    with pytest.raises(ValueError, match="exceeds"):
        alignment([10000000, 2, 1], 20)
    with pytest.raises(ValueError, match="Invalid"):
        alignment([1, 0, 2], 20)


def test_tokens_have_only_two_boundary_ids():
    np.testing.assert_array_equal(token_ids("abc", {"a": 2, "b": 3, "c": 4}), [[0, 2, 3, 4, 0]])


@pytest.mark.parametrize("length", [3, 11])
def test_rolled_lstm_matches_unpadded_pytorch(length):
    torch.manual_seed(0)
    original = torch.nn.LSTM(5, 7, bidirectional=True, batch_first=True).eval()
    adapted = RolledBiLSTM(original).eval()
    x = torch.randn(1, length, 5)
    with torch.no_grad():
        expected = original(x)[0]
        actual = adapted(x)[0]
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)


@pytest.mark.parametrize("transpose", [False, True])
def test_conv2d_rewrite_preserves_1d_arithmetic(transpose):
    cls = torch.nn.ConvTranspose1d if transpose else torch.nn.Conv1d
    original = cls(3, 4, 5, stride=2, padding=2).eval()
    adapted = Conv1dAs2d(original).eval()
    x = torch.randn(1, 3, 31)
    torch.testing.assert_close(adapted(x), original(x))
