from typing import Dict, Tuple
from torch import Tensor, nn
from captum.attr import LayerGradCam, LayerAttribution

from pnpxai.utils import format_into_tuple
from pnpxai.core.detector.types import Convolution
from pnpxai.explainers.base import Explainer
from pnpxai.explainers.utils import find_cam_target_layer
from pnpxai.explainers.errors import NoCamTargetLayerAndNotTraceableError

IMAGE_INTERPOLATE_MODES = ("bilinear", "bicubic")


class GradCam(Explainer):
    """
    GradCAM explainer.

    Supported Modules: `Convolution`

    Parameters:
        model (Module): The PyTorch model for which attribution is to be computed.
        interpolate_mode (Optional[str]): The interpolation mode used by the explainer. Available methods are: `"bilinear"` and `"bicubic"`
        **kwargs: Keyword arguments that are forwarded to the base implementation of the Explainer

    Reference:
        Ramprasaath R. Selvaraju, Michael Cogswell, Abhishek Das, Ramakrishna Vedantam, Devi Parikh, Dhruv Batra. Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization.
    """

    SUPPORTED_MODULES = [Convolution]

    def __init__(
        self, model: nn.Module, interpolate_mode: str = "bilinear", **kwargs
    ) -> None:
        super().__init__(model, **kwargs)
        self._layer = None
        self.interpolate_mode = interpolate_mode

    @property
    def layer(self):
        if self._layer is not None:
            return self._layer
        try:
            layer = find_cam_target_layer(self.model)
        except Exception:
            layer = None
        if layer is None:
            raise NoCamTargetLayerAndNotTraceableError(
                'You did not set cam target layer and',
                'it does not automatically determined.',
                'Please manually set the cam target layer by:',
                '`Explainer.set_target_layer(layer: nn.Module)`',
                'before attribute.'
            )
        return layer

    def set_target_layer(self, layer: nn.Module):
        return self.set_kwargs(_layer=layer)

    def attribute(self, inputs: Tensor, targets: Tensor) -> Tensor:
        """
        Computes attributions for the given inputs and targets.

        Args:
            inputs (torch.Tensor): The input data.
            targets (torch.Tensor): The target labels for the inputs.

        Returns:
            torch.Tensor: The result of the explanation.
        """
        forward_args, additional_forward_args = self._extract_forward_args(inputs)
        forward_args = format_into_tuple(forward_args)
        additional_forward_args = format_into_tuple(additional_forward_args)

        assert (
            len(forward_args) == 1
        ), "GradCam for multiple inputs is not supported yet."
        explainer = LayerGradCam(forward_func=self.model, layer=self.layer)

        attrs = explainer.attribute(
            forward_args[0],
            target=targets,
            additional_forward_args=additional_forward_args,
            attr_dim_summation=True,
        )
        upsampled = self._upsample(attrs, forward_args[0].shape[2:])
        return upsampled.detach()

    def _upsample(self, attrs: Tensor, size: Tuple[int, ...]) -> Tensor:
        # "bilinear" and "bicubic" are defined for images only. A series
        # (batch, channel, length) is upsampled as an image of height one,
        # so that these modes apply to it as well.
        as_image = attrs.dim() == 3 and self.interpolate_mode in IMAGE_INTERPOLATE_MODES
        if as_image:
            attrs, size = attrs.unsqueeze(-2), (1, *size)
        upsampled = LayerAttribution.interpolate(
            layer_attribution=attrs,
            interpolate_dims=size,
            interpolate_mode=self.interpolate_mode,
        )
        return upsampled.squeeze(-2) if as_image else upsampled

    def get_tunables(self) -> Dict[str, Tuple[type, dict]]:
        """
        Provides Tunable parameters for the optimizer

        Tunable parameters:
            `interpolate_mode` (str): Value can be selected of `"bilinear"` and `"bicubic"`
        """
        return {
            "interpolate_mode": (list, {"choices": ["bilinear", "bicubic"]}),
        }
