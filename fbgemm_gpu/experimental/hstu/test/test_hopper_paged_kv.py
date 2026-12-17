"""Regression tests for direct SM90 KV reads. Run from experimental/hstu with PYTHONPATH=src."""

import pytest
import torch


pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 9,
    reason="Hopper CuTe DSL requires SM90",
)


@pytest.mark.parametrize("page_size", [32, 64])
@pytest.mark.parametrize("dim,dtype", [(256, torch.bfloat16), (128, torch.float16)])
@torch.inference_mode()
def test_interleaved_paged_attention(page_size, dim, dtype):
    from hstu_hopper_dsl.hstu_ops_gpu import _paged_kv_planes, hstu_varlen_fwd_90_dsl

    rng = torch.Generator(device="cuda").manual_seed(931)
    opts = dict(dtype=dtype, device="cuda")

    def i32(values):
        return torch.tensor(values, dtype=torch.int32, device="cuda")

    heads = 4
    shape = (9, 2, page_size, heads, dim)
    table = torch.randn(*shape, generator=rng, **opts)
    planar = table.transpose(0, 1).contiguous().transpose(0, 1)
    strided = torch.empty(18, *shape[1:], **opts)[::2].copy_(table)
    unaligned = torch.empty(table.numel() + 1, **opts)[1:].view(shape).copy_(table)

    for cache, step in [(table, 2), (planar, 1), (strided, 1), (unaligned, 1), (table[:1], 1)]:
        pk, pv, actual_step = _paged_kv_planes(cache)
        assert actual_step == step
        for index, plane in enumerate((pk, pv)):
            assert plane.is_contiguous()
            if step == 2:
                assert plane.data_ptr() == cache[0, index].data_ptr()
            pages = plane.view(-1, page_size, heads, dim)[::step]
            assert torch.equal(pages, cache[:, index])

    # One partial final page, one full final page and a 32-token target suffix.
    q, k, v = [torch.randn(128, heads, dim, generator=rng, **opts) for _ in range(3)]
    history = (3 * page_size - 9, 4 * page_size)
    ids = torch.empty(7, dtype=torch.int32, device="cuda")

    def forward(cache):
        return hstu_varlen_fwd_90_dsl(
            q, k, v,
            cu_seqlens_q=i32([0, 64, 128]),
            cu_seqlens_k=i32([0, history[0] + 32, sum(history) + 64]),
            max_seqlen_q=64,
            max_seqlen_k=max(history) + 32,
            num_contexts=None,
            num_targets=i32([32, 32]),
            target_group_size=1,
            window_size_left=-1,
            window_size_right=0,
            alpha=dim**-0.5,
            paged_kv=cache,
            page_ids=ids,
            page_indptrs=i32([0, 3, 7]),
            last_page_lens=i32([page_size - 9, page_size]),
        )

    # Alternate layouts through the same compilation cache. Exercise the last
    # physical page in both sequences and verify that changing page IDs matters.
    previous = None
    for mapping in ([8, 2, 0, 4, 3, 6, 5], [3, 6, 1, 0, 8, 2, 7]):
        ids.copy_(i32(mapping))
        expected = forward(planar)
        assert torch.isfinite(expected).all() and expected.count_nonzero()
        if previous is not None:
            assert not torch.equal(previous, expected)
        for cache in (table, strided, unaligned, table):
            torch.testing.assert_close(forward(cache), expected, rtol=0, atol=0)
        previous = expected
