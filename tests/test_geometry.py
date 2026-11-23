import math

import torch

from cadence import geometry as g


def smooth(h, w, device, seed=0):
    gen = torch.Generator().manual_seed(seed)
    coarse = torch.rand(1, 3, h // 8 + 2, w // 8 + 2, generator=gen)
    return (0.2 + 0.6 * torch.nn.functional.interpolate(coarse, (h, w), mode='bicubic', align_corners=True)[0]).to(device)


def test_whole_pixel_translation_copies_values(device):
    image = torch.rand(3, 40, 60, device=device)
    out, valid = g.warp(image, g.translation(7, -3))
    assert torch.equal(out[:, 3:, :53], image[:, :37, 7:])
    assert valid[3:, :53].all() and not valid[:3].any() and not valid[:, 53:].any()


def test_sub_pixel_translation_round_trip_is_close(device):
    image = smooth(96, 128, device)
    there, _ = g.warp(image, g.translation(3.4, -2.6))
    back, _ = g.warp(there, g.translation(-3.4, 2.6))
    assert (back - image)[:, 16:-16, 16:-16].abs().max() < 2e-3


def test_general_path_matches_translation_path(device):
    image = smooth(64, 80, device, 1)
    m = g.translation(2.3, 1.7)
    fast, _ = g.warp(image, m)
    sx, sy = g.grid(m, (64, 80), device)
    slow = g._warp_general(image, sx, sy)
    assert (fast - slow).abs().max() < 1e-5


def test_similarity_reads_where_the_matrix_says(device):
    image = smooth(120, 160, device, 2)
    m = g.about(g.similarity(1.02, 0.01, 0.3, -0.2), 80, 60)
    out, _ = g.warp(image, m)
    reference, _ = g.sample(image, m)
    assert (out - reference)[:, 8:-8, 8:-8].abs().max() < 2e-2


def test_flat_image_stays_flat(device):
    image = torch.full((3, 32, 32), 0.37, device=device)
    for m in (g.translation(0.5, 0.25), g.about(g.similarity(1.1, 0.2, 0, 0), 16, 16)):
        out, _ = g.warp(image, m)
        assert (out - 0.37).abs().max() < 1e-6


def test_apply_and_grid_agree(device):
    m = g.about(g.similarity(1.3, math.pi / 7, 5, -2), 10, 20).to(device)
    sx, sy = g.grid(m, (4, 5), device)
    p = g.apply(m, torch.tensor([[3.0, 2.0]], dtype=torch.float64, device=device))
    assert torch.allclose(torch.stack([sx[2, 3], sy[2, 3]]), p[0])


def test_interval_residual_is_zero_on_a_moved_copy_and_not_on_a_change(device):
    a = smooth(64, 96, device, 3)
    b, _ = g.warp(a, g.translation(-5.5, 0))
    r, valid = g.interval_residual(a, b, g.translation(5.5, 0))
    assert valid[:, :-6].all() and r[8:-8, 8:-16].max() < 8e-3
    changed = b.clone()
    changed[:, 20:30, 40:50] += 0.2
    r2, _ = g.interval_residual(a, changed, g.translation(5.5, 0))
    assert r2[22:28, 37:42].min() > 0.1


def test_a_box_of_a_warp_is_that_box_of_the_whole_warp_to_the_bit(device):
    image = smooth(48, 64, device, 4)
    for m in (g.translation(3.4, -2.6), g.translation(-5, 2), g.translation(70.3, 0.5),
              g.about(g.similarity(1.02, 0.01, 0.3, -0.2), 32, 24)):
        whole, _ = g.warp(image, m)
        for r0, r1, c0, c1 in ((0, 48, 0, 64), (5, 9, 0, 3), (40, 48, 60, 64), (10, 11, 30, 31)):
            assert torch.equal(g.warp_box(image, m, (r0, r1, c0, c1)), whole[:, r0:r1, c0:c1])
