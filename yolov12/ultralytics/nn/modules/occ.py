import torch
import torch.nn as nn


class OAFusion(nn.Module):
    """
    Occlusion-Aware Feature Fusion (OAF).

    Learns spatially adaptive weights for two input feature maps
    and returns their weighted concatenation.
    """

    def __init__(self):
        super().__init__()

        # Predict spatial weights for the two input feature maps.
        self.gate = nn.Conv2d(
            2, 2,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=True
        )

        # Start with equal contribution from both feature maps.
        nn.init.zeros_(self.gate.weight)
        nn.init.zeros_(self.gate.bias)

    def forward(self, x):
        if not isinstance(x, (list, tuple)) or len(x) != 2:
            raise ValueError("OAFusion expects exactly two input feature maps.")

        x1, x2 = x

        if x1.shape != x2.shape:
            raise ValueError(
                f"Input feature shapes must match: {x1.shape} vs {x2.shape}"
            )

        # Spatial descriptors for both feature maps.
        descriptor = torch.cat(
            [
                x1.mean(dim=1, keepdim=True),
                x2.mean(dim=1, keepdim=True)
            ],
            dim=1
        )

        # Learn spatially adaptive fusion weights.
        weights = torch.softmax(self.gate(descriptor), dim=1)

        # Preserve both feature streams with learned weighting.
        fused = torch.cat(
            [
                x1 * weights[:, 0:1],
                x2 * weights[:, 1:2]
            ],
            dim=1
        )

        return fused
