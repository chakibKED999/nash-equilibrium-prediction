"""Tests unitaires pour les signatures et la détection de fuite du dataset."""

import numpy as np

from src.data.gen_dataset import game_signature


def test_game_signature_affine_invariance_and_distinctness():
    A = np.array([[1.0, 2.0], [3.0, 4.0]])
    B = np.array([[0.0, -1.0], [2.0, 1.0]])
    sig1 = game_signature(A, B)
    sig2 = game_signature(5.0 * A + 10.0, 2.0 * B - 3.0)
    assert sig1 == sig2

    A_diff = np.array([[1.0, 2.0], [3.0, 5.0]])
    assert game_signature(A_diff, B) != sig1
