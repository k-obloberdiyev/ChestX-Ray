"""Region slices (cxr.volume.regions): the organ mask, its slice range and the slices the chat shows, on phantoms."""
import copy
import time

import numpy as np
import pytest

from cxr.volume import Series, load_config, pick_slices
from cxr.volume.regions import chat_slices, organ_mask, region_range, slice_rule

CFG = load_config()


def make(pixels, modality="CT", spacing=(2.5, 0.7, 0.7), body_part="CHEST") -> Series:
    return Series(uid="u", modality=modality, description="", body_part=body_part, pixels=pixels, spacing=spacing,
                  source="test")


def disc(shape, cy, cx, r):
    y, x = np.ogrid[:shape[0], :shape[1]]
    return (y - cy) ** 2 + (x - cx) ** 2 <= r ** 2


def ct_phantom(n=40, size=64):
    """Outside air (-1000) and scanner padding (-2048), a 40 HU body in every slice, two lungs (-850 HU) in slices
    10-29, a bowel-gas pocket in slice 5 and a hollow table under the body whose foam (-950 HU) is enclosed by its
    shell: neither the gas nor the foam is lung."""
    vol = np.full((n, size, size), -1000, np.int16)
    vol[:, :2] = -2048  # padding outside the field of view
    plane = (size, size)
    vol[:, disc(plane, 30, 32, 24)] = 40
    for cx in (21, 43):
        vol[10:30, disc(plane, 30, cx, 8)] = -850
    vol[5, disc(plane, 40, 32, 2)] = -900
    vol[:, 57:63, 4:60] = 200   # table shell, apart from the body (which ends at row 54)
    vol[:, 58:62, 6:58] = -950  # foam inside it
    return vol


def mr_head(n=30, size=64, centre=14, radius=12, seed=0):
    """A bright ball (the head) with a dark core (a ventricle: a hole the mask fills) in faint noise."""
    rng = np.random.default_rng(seed)
    vol = np.abs(rng.normal(0, 5, (n, size, size))).astype(np.float32)
    z, y, x = np.ogrid[:n, :size, :size]
    d2 = (z - centre) ** 2 + (y - 32) ** 2 + (x - 32) ** 2
    vol[d2 <= radius ** 2] = 500
    vol[d2 <= 3 ** 2] = 30
    return vol


def test_ct_lungs_are_the_air_inside_the_body():
    s = make(ct_phantom())
    mask = organ_mask(s, CFG)
    assert mask.shape == s.pixels.shape and mask.dtype == bool
    assert mask[20, 30, 21] and mask[20, 30, 43]        # both lungs
    assert not mask[20, 0, 0] and not mask[20, 1, 32]   # outside air, padding
    assert not mask[20, 30, 32]                         # the body itself
    assert not mask[5].any()                            # bowel gas: far smaller than the lungs
    assert not mask[:, 58:62].any()                     # foam in the table: outside the body
    assert region_range(s, CFG) == (10, 29)


def test_ct_mask_is_computed_on_a_subsample_and_returned_full_size():
    cfg = copy.deepcopy(CFG)
    cfg["regions"]["mask_size"] = 32  # every 2nd pixel of the 64 x 64 phantom
    s = make(ct_phantom())
    mask = organ_mask(s, cfg)
    assert mask.shape == s.pixels.shape and mask[20, 30, 21] and not mask[20, 0, 0]
    assert region_range(s, cfg) == (10, 29)


def test_pixels_can_be_a_read_only_memmap(tmp_path):
    np.save(tmp_path / "ct.npy", ct_phantom())
    np.save(tmp_path / "mr.npy", mr_head().astype(np.float16))
    ct = make(np.load(tmp_path / "ct.npy", mmap_mode="r"))
    mr = make(np.load(tmp_path / "mr.npy", mmap_mode="r"), "MR", (1.0, 1.0, 1.0))
    assert region_range(ct, CFG) == (10, 29) and organ_mask(ct, CFG).any()
    assert region_range(mr, CFG)[0] > 0 and len(chat_slices(mr, 8, (14,), CFG)) == 8
    assert not ct.pixels.flags.writeable


def test_mr_head_is_the_bright_ball_with_its_holes_filled():
    s = make(mr_head(), "MR", (1.0, 1.0, 1.0))
    mask = organ_mask(s, CFG)
    assert mask[14, 32, 32]                      # the dark ventricle counts as head
    assert not mask[14, 2, 2] and not mask[0].any() and not mask[29].any()
    first, last = region_range(s, CFG)
    assert 2 <= first <= 4 and 24 <= last <= 26  # the ball spans slices 2-26; its thin caps are left out


def test_head_ct_uses_the_head_mask():
    vol = np.full((30, 64, 64), -1000, np.int16)
    z, y, x = np.ogrid[:30, :64, :64]
    vol[(z - 14) ** 2 + (y - 32) ** 2 + (x - 32) ** 2 <= 144] = 40
    vol[14, 30:34, 30:34] = -900  # sinus air: would be "lung" on a chest CT
    s = make(vol, body_part="HEAD", spacing=(1.0, 0.5, 0.5))
    first, last = region_range(s, CFG)
    assert 2 <= first <= 4 and 24 <= last <= 26


def test_a_scan_down_to_the_neck_keeps_the_brain_below_the_vertex():
    """A neck (cylinder) under a head (ball) whose top tapers: only max_extent_mm below the vertex is kept."""
    n, size = 60, 64
    vol = np.zeros((n, size, size), np.float32)
    plane = disc((size, size), 32, 32, 10)
    vol[:35, plane] = 400
    z, y, x = np.ogrid[:n, :size, :size]
    vol[(z - 40) ** 2 + (y - 32) ** 2 + (x - 32) ** 2 <= 15 ** 2] = 400
    s = make(vol, "MR", (4.0, 1.0, 1.0))
    first, last = region_range(s, CFG)
    extent = int(CFG["regions"]["head"]["max_extent_mm"] / 4.0)
    assert 52 <= last <= 55 and first == last - extent + 1
    # Cut through the brain at the top (no tapering vertex): nothing is clipped.
    assert region_range(make(vol[:40], "MR", (4.0, 1.0, 1.0)), CFG) == (0, 39)


@pytest.mark.parametrize("pixels, modality", [
    (np.full((20, 32, 32), -1000, np.int16), "CT"),   # all air: nothing inside a body
    (np.full((20, 32, 32), 40, np.int16), "CT"),      # all soft tissue: no air at all
    (np.zeros((20, 32, 32), np.float32), "MR"),       # a blank MR
    (np.full((20, 32, 32), 7, np.float32), "MR"),     # a constant MR: nothing stands out
])
def test_nothing_found_falls_back_to_the_whole_scan(pixels, modality):
    s = make(pixels, modality)
    assert region_range(s, CFG) == (0, 19)
    assert chat_slices(s, 5, cfg=CFG) == pick_slices(20, 5)


def test_chat_slices_without_focus_spread_over_the_region():
    s = make(ct_phantom())
    picked = chat_slices(s, 6, cfg=CFG)
    assert picked == [10, 14, 18, 21, 25, 29] == [10 + k for k in pick_slices(20, 6)]
    # A region smaller than max_slices: all of its slices, nothing from outside it.
    assert chat_slices(s, 24, cfg=CFG) == list(range(10, 30))


def test_focus_comes_first_with_its_neighbours():
    s = make(ct_phantom())  # 2.5 mm slices: neighbours 5 mm away are 2 slices away
    picked = chat_slices(s, 8, focus=[35], cfg=CFG)  # a finding outside the lungs still goes in
    assert {33, 35, 37} <= set(picked) and len(picked) == 8 and picked == sorted(set(picked))
    rest = [i for i in picked if i not in (33, 35, 37)]
    assert rest == [10 + k for k in pick_slices(20, 5)]


def test_all_focus_slices_go_in_before_any_neighbour():
    s = make(ct_phantom())
    assert chat_slices(s, 3, focus=[5, 30, 12, 20], cfg=CFG) == [5, 12, 30]  # the first three, sorted
    assert chat_slices(s, 4, focus=[20, 12], cfg=CFG) == [12, 18, 20, 22]    # both, then 20's neighbours
    # Repeats and outsiders are ignored; the one slice left is the middle of the rest of the region.
    assert chat_slices(s, 4, focus=[20, 20, -1, 999], cfg=CFG) == [18, 19, 20, 22]
    with pytest.raises(ValueError):
        chat_slices(s, 0, cfg=CFG)


def test_slice_rule_follows_the_region_settings():
    cfg = copy.deepcopy(CFG)
    base = slice_rule(cfg)
    assert base == slice_rule(copy.deepcopy(CFG)) and base.startswith("region:")
    cfg["regions"]["lung"]["min_area_fraction"] = 0.5
    assert slice_rule(cfg) != base


def test_a_full_size_ct_is_quick():
    """133 x 512 x 512 int16, as the demo chest CT: the chat computes this on every question."""
    vol = np.full((133, 512, 512), -1000, np.int16)
    vol[:, disc((512, 512), 256, 256, 200)] = 40
    for cx in (170, 342):
        vol[30:110, disc((512, 512), 256, cx, 70)] = -850
    s = make(vol, spacing=(2.5, 0.7, 0.7))
    start = time.perf_counter()
    assert region_range(s, CFG) == (30, 109)
    assert time.perf_counter() - start < 3  # about 0.1 s on a laptop; loose for slow CI
