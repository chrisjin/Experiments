"""Fused FP32 strict-history reduction and analytic backward on CUDA."""
import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice


@triton.jit
def message(u, v, kind: tl.constexpr):
    if kind == 0:
        return u * v
    if kind == 1:
        return libdevice.tanh(u) * libdevice.tanh(v)
    plus = tl.abs(u + v)
    minus = tl.abs(u - v)
    soft_plus = libdevice.log1p(tl.exp(-2.0 * plus))
    soft_minus = libdevice.log1p(tl.exp(-2.0 * minus))
    return 0.5 * ((plus - minus) + (soft_plus - soft_minus))


@triton.jit
def derivatives(u, v, kind: tl.constexpr):
    if kind == 0:
        return v, u
    elif kind == 1:
        a = libdevice.tanh(u)
        b = libdevice.tanh(v)
        return (1.0 - a * a) * b, a * (1.0 - b * b)
    else:
        plus = libdevice.tanh(u + v)
        minus = libdevice.tanh(u - v)
        return 0.5 * (plus - minus), 0.5 * (plus + minus)


@triton.jit
def relation(Q, K, P, b, t, i, c, mask, length: tl.constexpr, kind: tl.constexpr):
    lag = t - i - 1
    if kind == 3:
        relative = 0.0
    else:
        relative = tl.load(P + lag * 64 + c, mask & (lag >= 0) & (lag < 64), 0.0)
    if kind == 2:
        return relative, 0.0, 0.0
    else:
        q = tl.load(Q + (b * length + t) * 64 + c, (t >= 0) & (t < length), 0.0)
        k = tl.load(K + (b * length + i) * 64 + c, (i >= 0) & (i < length), 0.0)
        return q * k + relative, q, k


@triton.jit
def by_query(Q, K, B, P, Valid, Out, Grad, DQ, length: tl.constexpr,
             start: tl.constexpr, steps: tl.constexpr, kind: tl.constexpr,
             backward: tl.constexpr):
    batch = tl.program_id(0)
    t = tl.program_id(1) + start
    c = tl.program_id(2) * 32 + tl.arange(0, 32)[None, :]
    i = tl.arange(0, steps)[:, None]
    key_valid = tl.load(Valid + batch * length + i, i < length, False)
    mask = (i < t) & key_valid
    u, _, k = relation(Q, K, P, batch, t, i, c, mask, length, kind)
    v = tl.load(B + (batch * length + i) * 64 + c, mask, 0.0)
    out_index = (batch * (length - start) + t - start) * 64 + c
    if backward:
        du, _ = derivatives(u, v, kind)
        grad = tl.load(Grad + out_index)
        dq = tl.sum(tl.where(mask, du * k, 0.0), axis=0) * tl.reshape(grad, (32,))
        tl.store(DQ + (batch * length + t) * 64 + tl.reshape(c, (32,)), dq)
    else:
        result = tl.sum(tl.where(mask, message(u, v, kind), 0.0), axis=0)
        tl.store(Out + tl.reshape(out_index, (32,)), result)


@triton.jit
def by_key(Q, K, B, P, Valid, Grad, DK, DB, length: tl.constexpr,
           start: tl.constexpr, steps: tl.constexpr, kind: tl.constexpr):
    batch = tl.program_id(0)
    i = tl.program_id(1)
    c = tl.program_id(2) * 32 + tl.arange(0, 32)[None, :]
    t = tl.arange(0, steps)[:, None] + start
    key_valid = tl.load(Valid + batch * length + i)
    mask = (i < t) & (t < length) & key_valid
    u, q, _ = relation(Q, K, P, batch, t, i, c, mask, length, kind)
    key_index = (batch * length + i) * 64 + c
    v = tl.load(B + key_index)
    grad = tl.load(Grad + (batch * (length - start) + t - start) * 64 + c, mask, 0.0)
    du, dv = derivatives(u, v, kind)
    if kind != 2:
        dk = tl.sum(tl.where(mask, du * q * grad, 0.0), axis=0)
        tl.store(DK + tl.reshape(key_index, (32,)), dk)
    db = tl.sum(tl.where(mask, dv * grad, 0.0), axis=0)
    tl.store(DB + tl.reshape(key_index, (32,)), db)


@triton.jit
def by_lag(Q, K, B, P, Valid, Grad, DP, length: tl.constexpr,
           start: tl.constexpr, steps: tl.constexpr, kind: tl.constexpr):
    batch = tl.program_id(0)
    lag = tl.program_id(1) + 1
    c = tl.program_id(2) * 32 + tl.arange(0, 32)[None, :]
    t = tl.arange(0, steps)[:, None] + start
    i = t - lag
    key_valid = tl.load(Valid + batch * length + i, (i >= 0) & (i < length), False)
    mask = (i >= 0) & (t < length) & key_valid
    u, _, _ = relation(Q, K, P, batch, t, i, c, mask, length, kind)
    v = tl.load(B + (batch * length + i) * 64 + c, mask, 0.0)
    grad = tl.load(Grad + (batch * (length - start) + t - start) * 64 + c, mask, 0.0)
    du, _ = derivatives(u, v, kind)
    dp = tl.sum(tl.where(mask, du * grad, 0.0), axis=0)
    tl.store(DP + (batch * (length - 1) + lag - 1) * 64 + tl.reshape(c, (32,)), dp)


class PairSum(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, b, positions, valid, kind, start):
        q, k, b, positions, valid = (x.contiguous() for x in (q, k, b, positions, valid))
        batch, length, width = b.shape
        kind = "FGHIJ".index(kind)
        output = b.new_empty(batch, length - start, width)
        by_query[(batch, length - start, 2)](
            q, k, b, positions, valid, output, output, output, length, start,
            triton.next_power_of_2(length), kind, False,
        )
        ctx.save_for_backward(q, k, b, positions, valid)
        ctx.kind, ctx.start = kind, start
        return output

    @staticmethod
    def backward(ctx, grad):
        q, k, b, positions, valid = ctx.saved_tensors
        batch, length, width = b.shape
        kind, start = ctx.kind, ctx.start
        grad = grad.contiguous()
        query_steps = triton.next_power_of_2(length - start)
        dq = torch.zeros_like(q) if kind != 2 else None
        dk = torch.empty_like(k) if kind != 2 else None
        db = torch.empty_like(b)
        if kind != 2:
            by_query[(batch, length - start, 2)](
                q, k, b, positions, valid, grad, grad, dq, length, start,
                triton.next_power_of_2(length), kind, True,
            )
        by_key[(batch, length, 2)](
            q, k, b, positions, valid, grad, dk if dk is not None else db, db,
            length, start, query_steps, kind,
        )
        dp = None
        if kind != 3:
            dp = torch.zeros_like(positions)
            if length > 1:
                partial = b.new_empty(batch, length - 1, width)
                by_lag[(batch, length - 1, 2)](
                    q, k, b, positions, valid, grad, partial, length, start, query_steps, kind,
                )
                dp[:length - 1] = partial.sum(0)
        return dq, dk, db, dp, None, None, None
