from typing import Optional, Sequence

from torch import Tensor
import torch
from torch import nn
from torch.nn import functional as F

from pnpxai.explainers.rap.rules.functions import MatMul, SoftMax
from pnpxai.explainers.rap.rules.base import RelProp, RelPropSeparate, RelPropSimple, _TensorOrTensors, safe_divide
from pnpxai.utils import linear_from_params


def parse_arg_by_name(name, idx, args=None, kwargs=None, default=None):
    args = args or []
    kwargs = kwargs or {}
    return kwargs.get(name, args[idx] if len(args) > idx else default)


class Identity(RelProp):
    pass


class Dropout(RelProp):
    pass


class MaxPool2d(RelPropSimple):
    pass


class MaxPool1d(RelPropSimple):
    pass


class AdaptiveAvgPool2d(RelPropSimple):
    pass


class AdaptiveAvgPool1d(RelPropSimple):
    pass


class AvgPool1d(RelPropSimple):
    pass


class AvgPool2d(RelPropSimple):
    pass


class BatchNorm1d(RelProp):
    pass


class BatchNorm2d(RelProp):
    pass


class LayerNorm(RelProp):
    pass


class Linear(RelPropSeparate):
    @property
    def agg_dims(self):
        return -1

    def forward(self, weights: Tensor, inputs: Tensor) -> Tensor:
        return F.linear(weights, inputs)

    def first_prop(self, pd, px, nx, pw, nw):
        Rpp = self.forward(px, pw) * pd
        Rpn = self.forward(px, nw) * pd
        Rnp = self.forward(nx, pw) * pd
        Rnn = self.forward(nx, nw) * pd
        Pos = (Rpp + Rnn).sum(dim=-1, keepdim=True)
        Neg = (Rpn + Rnp).sum(dim=-1, keepdim=True)

        Z1 = self.forward(px, pw)
        Z2 = self.forward(px, nw)
        Z3 = self.forward(nx, pw)
        Z4 = self.forward(nx, nw)

        S1 = safe_divide(Rpp, Z1)
        S2 = safe_divide(Rpn, Z2)
        S3 = safe_divide(Rnp, Z3)
        S4 = safe_divide(Rnn, Z4)
        C1 = px * self.gradprop(Z1, px, S1)[0]
        C2 = px * self.gradprop(Z2, px, S2)[0]
        C3 = nx * self.gradprop(Z3, nx, S3)[0]
        C4 = nx * self.gradprop(Z4, nx, S4)[0]
        bias = self.module.bias if self.module.bias is not None else 0.
        bp = bias * pd * safe_divide(Pos, Pos + Neg)
        bn = bias * pd * safe_divide(Neg, Pos + Neg)
        Sb1 = safe_divide(bp, Z1)
        Sb2 = safe_divide(bn, Z2)
        Cb1 = px * self.gradprop(Z1, px, Sb1)[0]
        Cb2 = px * self.gradprop(Z2, px, Sb2)[0]
        return C1 + C4 + Cb1 + C2 + C3 + Cb2

    def redistribute(self, Rp_tmp):
        Rp = torch.clamp(Rp_tmp, min=0)
        Rn = torch.clamp(Rp_tmp, max=0)
        R_tot = (Rp - Rn).sum(dim=-1, keepdim=True)
        Rp_tmp3 = safe_divide(Rp, R_tot) * \
            (Rp + Rn).sum(dim=-1, keepdim=True)
        Rn_tmp3 = -safe_divide(Rn, R_tot) * \
            (Rp + Rn).sum(dim=-1, keepdim=True)
        return Rp_tmp3 + Rn_tmp3

    def relprop(self, rel: _TensorOrTensors, inputs: _TensorOrTensors, outputs: _TensorOrTensors, args=None, kwargs=None):
        pos_w = torch.clamp(self.module.weight, min=0)
        neg_w = torch.clamp(self.module.weight, max=0)
        pos_x = torch.clamp(inputs, min=0)
        neg_x = torch.clamp(inputs, max=0)

        if torch.is_tensor(rel) and rel.max() == 1:  # first propagation
            rel = self.first_prop(rel, pos_x, neg_x, pos_w, neg_w)
            return self.redistribute(rel)

        return self.backward(rel, pos_x, neg_x, pos_w, neg_w)


class Conv2d(RelPropSeparate):
    @property
    def agg_dims(self):
        return list(range(1, 4))

    def forward(self, inputs: Tensor, weights: Tensor) -> Tensor:
        return torch.conv2d(
            inputs, weights, stride=self.module.stride, padding=self.module.padding,
            dilation=self.module.dilation, groups=self.module.groups,
        )

    def gradprop_trans(self, inputs, outputs, DY, weight):
        padding = self.module.padding
        stride = self.module.stride
        dilation = self.module.dilation
        kernel_size = self.module.kernel_size

        # the rows and columns of the input that the strides did not reach
        output_padding = tuple(
            inputs.size(dim + 2) - (
                (outputs.size(dim + 2) - 1) * stride[dim] - 2 * padding[dim]
                + dilation[dim] * (kernel_size[dim] - 1) + 1
            )
            for dim in range(2)
        )
        return F.conv_transpose2d(
            DY, weight, stride=stride, padding=padding, output_padding=output_padding,
            groups=self.module.groups, dilation=dilation,
        )

    def final_backward(self, rel: Tensor, inputs: Tensor, outputs: Tensor, pos_w: Tensor, neg_w: Tensor):
        agg_dims = tuple(range(1, inputs.ndim))
        template = torch.zeros_like(inputs)
        low = template + torch.amin(inputs, dim=agg_dims, keepdim=True)
        high = template + torch.amax(inputs, dim=agg_dims, keepdim=True)

        norm_out = self.forward(inputs, self.module.weight) \
            - self.forward(low, pos_w) \
            - self.forward(high, neg_w)

        scale = safe_divide(rel, norm_out)

        rel = inputs * self.gradprop_trans(inputs, outputs, scale, self.module.weight) \
            - low * self.gradprop_trans(inputs, outputs, scale, pos_w) \
            - high * self.gradprop_trans(inputs, outputs, scale, neg_w)

        return rel

    def relprop(self, rel, inputs: _TensorOrTensors, outputs: _TensorOrTensors, args=None, kwargs=None):
        pos_w = torch.clamp(self.module.weight, min=0)
        neg_w = torch.clamp(self.module.weight, max=0)
        pos_x = torch.clamp(inputs, min=0)
        neg_x = torch.clamp(inputs, max=0)

        if inputs.shape[1] == 3:
            return self.final_backward(rel, inputs, outputs, pos_w, neg_w)

        return self.backward(rel, pos_x, neg_x, pos_w, neg_w)


class Conv1d(RelPropSeparate):
    @property
    def agg_dims(self):
        return list(range(1, 3))

    def forward(self, inputs: Tensor, weights: Tensor) -> Tensor:
        return torch.conv1d(
            inputs, weights, stride=self.module.stride, padding=self.module.padding,
            dilation=self.module.dilation, groups=self.module.groups,
        )

    def relprop(self, rel, inputs: _TensorOrTensors, outputs: _TensorOrTensors, args=None, kwargs=None):
        pos_w = torch.clamp(self.module.weight, min=0)
        neg_w = torch.clamp(self.module.weight, max=0)
        pos_x = torch.clamp(inputs, min=0)
        neg_x = torch.clamp(inputs, max=0)

        return self.backward(rel, pos_x, neg_x, pos_w, neg_w)


class MultiHeadAttention(RelProp):
    """
    Propagates relevance through ``nn.MultiheadAttention`` with the rules of the
    operations it consists of: the linear projections of query, key and value,
    the two matrix products, the softmax and the output projection.
    """

    def relprop(self, rel: Tensor, inputs: _TensorOrTensors, outputs: _TensorOrTensors, args=None, kwargs=None) -> _TensorOrTensors:
        module: nn.MultiheadAttention = self.module
        sources = [
            parse_arg_by_name(name, idx, args, kwargs)
            for idx, name in enumerate(('query', 'key', 'value'))
        ]
        key_padding_mask = parse_arg_by_name('key_padding_mask', 3, args, kwargs)
        attn_mask = parse_arg_by_name('attn_mask', 5, args, kwargs)
        is_batched = sources[0].dim() == 3

        def swap_layout(x: Tensor) -> Tensor:
            # between the layout of the caller and (sequence, batch, features)
            if is_batched:
                return x.transpose(1, 0) if module.batch_first else x
            return x.unsqueeze(1) if x.dim() == 2 else x.squeeze(1)

        # The forward pass, in the steps of F.multi_head_attention_forward
        query, key, value = (swap_layout(x) for x in sources)
        tgt_len, bsz, embed_dim = query.shape
        num_heads, head_dim = module.num_heads, module.head_dim

        projections = self._in_projections()
        q, k, v = (
            projection(x) for projection, x in zip(projections, (query, key, value))
        )
        if module.bias_k is not None:
            k = torch.cat([k, module.bias_k.repeat(1, bsz, 1)])
            v = torch.cat([v, module.bias_v.repeat(1, bsz, 1)])

        def split_heads(x: Tensor) -> Tensor:
            return x.contiguous().view(x.shape[0], bsz * num_heads, head_dim).transpose(0, 1)

        q, k, v = split_heads(q), split_heads(k), split_heads(v)
        if module.add_zero_attn:
            zeros = k.new_zeros(bsz * num_heads, 1, head_dim)
            k, v = torch.cat([k, zeros], dim=1), torch.cat([v, zeros], dim=1)

        k_t = k.transpose(-2, -1)
        scores = torch.bmm(q, k_t)
        scaled = scores / head_dim ** .5
        mask = self._additive_mask(key_padding_mask, attn_mask, bsz, k.shape[1], scaled.dtype)
        if mask is not None:
            scaled = scaled + mask
        attn = F.softmax(scaled, dim=-1)
        attended = torch.bmm(attn, v)
        merged = attended.transpose(0, 1).contiguous().view(tgt_len, bsz, embed_dim)
        projected = module.out_proj(merged)

        # The relevance, back through the same steps
        rel = Linear(module.out_proj).relprop(swap_layout(rel), merged, projected)
        rel = rel.contiguous().view(tgt_len, bsz * num_heads, head_dim).transpose(0, 1)
        rel_attn, rel_v = MatMul().relprop(rel, (attn, v), attended)
        # a masked position has no score to weigh its relevance with
        scaled = torch.where(scaled.isinf(), torch.zeros_like(scaled), scaled)
        rel_scores = SoftMax().relprop(rel_attn, scaled, attn, None, {'dim': -1})
        rel_q, rel_k_t = MatMul().relprop(rel_scores, (q, k_t), scores)
        rel_k = rel_k_t.transpose(-2, -1)
        if module.add_zero_attn:
            rel_k, rel_v = rel_k[:, :-1], rel_v[:, :-1]

        def merge_heads(x: Tensor) -> Tensor:
            return x.transpose(0, 1).contiguous().view(x.shape[1], bsz, embed_dim)

        rel_q, rel_k, rel_v = merge_heads(rel_q), merge_heads(rel_k), merge_heads(rel_v)
        if module.bias_k is not None:
            rel_k, rel_v = rel_k[:-1], rel_v[:-1]

        rels = [
            swap_layout(Linear(projection).relprop(rel, x, None))
            for projection, rel, x in zip(projections, (rel_q, rel_k, rel_v), (query, key, value))
        ]
        return self._relevance_per_input(rels, sources, inputs)

    def _in_projections(self) -> Sequence[nn.Linear]:
        module = self.module
        if module._qkv_same_embed_dim:
            weights = module.in_proj_weight.chunk(3)
        else:
            weights = (module.q_proj_weight, module.k_proj_weight, module.v_proj_weight)
        if module.in_proj_bias is None:
            biases = (None, None, None)
        else:
            biases = module.in_proj_bias.chunk(3)
        return [linear_from_params(weight, bias) for weight, bias in zip(weights, biases)]

    def _additive_mask(
        self, key_padding_mask, attn_mask, bsz: int, src_len: int, dtype
    ) -> Optional[Tensor]:
        # The two masks as one tensor that is added to the attention scores.
        def additive(mask: Tensor) -> Tensor:
            if mask.dtype == torch.bool:
                mask = torch.zeros_like(mask, dtype=dtype).masked_fill(mask, float('-inf'))
            # bias_k and add_zero_attn append positions that are not masked
            return F.pad(mask.to(dtype), (0, src_len - mask.shape[-1]))

        merged = None
        if attn_mask is not None:
            merged = additive(attn_mask)
            if merged.dim() == 2:
                merged = merged.unsqueeze(0)
        if key_padding_mask is not None:
            key_padding_mask = additive(key_padding_mask).view(bsz, 1, 1, src_len) \
                .expand(-1, self.module.num_heads, -1, -1) \
                .reshape(bsz * self.module.num_heads, 1, src_len)
            merged = key_padding_mask if merged is None else merged + key_padding_mask
        return merged

    @staticmethod
    def _relevance_per_input(
        rels: Sequence[Tensor], sources: Sequence[Tensor], inputs: _TensorOrTensors
    ) -> _TensorOrTensors:
        # Query, key and value can be one and the same input, as in self-attention.
        # A mask is an input as well and takes no relevance.
        def relevance_of(tensor: Tensor) -> Tensor:
            parts = [rel for rel, source in zip(rels, sources) if source is tensor]
            return sum(parts) if parts else torch.zeros_like(tensor)

        if torch.is_tensor(inputs):
            return relevance_of(inputs)
        return [relevance_of(tensor) for tensor in inputs]
