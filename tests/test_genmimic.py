import pytest
import torch

from genmimic_pytorch import GenMimic

def test_genmimic_raises_not_implemented():
    model = GenMimic()

    with pytest.raises(NotImplementedError):
        model(torch.randn(1, 3, 2, 32, 32))
