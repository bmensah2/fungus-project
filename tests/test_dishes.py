"""Finding the dishes in a picture (run: python -m pytest tests/test_dishes.py -q).  Synthetic pictures."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2
import numpy as np
import pytest

from fungus import core

W, H = 1400, 933


def dish_picture(centres, inner=190, bg=70, dish=165, seed=0, noise=6, light=False, colony=True, size=(W, H)):
    """Dishes (a light rim, an agar disc and a colony) on a dark bench, with uneven light and noise."""
    w, h = size
    rng = np.random.default_rng(seed)
    img = np.full((h, w, 3), bg, np.float32)
    xx = np.arange(w)[None, :, None]
    img += (xx / w - 0.5) * 18
    for cx, cy in centres:
        outer = int(inner * core.RIM_RATIO)
        cv2.circle(img, (cx, cy), outer, (dish + 20,) * 3, -1)
        cv2.circle(img, (cx, cy), inner, (dish, dish - 5, dish - 12), -1)
        cv2.circle(img, (cx, cy), outer, (dish + 45,) * 3, 3)
        if colony:
            cv2.circle(img, (cx + 10, cy - 5), int(inner * 0.4), (90, 170, 100), -1)
    img += rng.normal(0, noise, img.shape)
    img = cv2.GaussianBlur(np.clip(img, 0, 255).astype(np.uint8), (3, 3), 0)
    return 255 - img if light else img


TWO = [(380, 466), (1020, 466)]
FOUR = [(350, 250), (1050, 250), (350, 680), (1050, 680)]
SIX = [(250, 250), (700, 250), (1150, 250), (250, 680), (700, 680), (1150, 680)]


@pytest.mark.parametrize("centres,inner", [([(700, 466)], 250), (TWO, 250), (FOUR, 190), (SIX, 170)])
@pytest.mark.parametrize("style", [{}, {"light": True}, {"noise": 15}, {"bg": 150, "dish": 110}])
def test_every_dish_is_found_whatever_the_bench_looks_like(centres, inner, style):
    found = core.find_dishes(dish_picture(centres, inner, **style), inner * 2)
    assert len(found) == len(centres)
    for dish, (cx, cy) in zip(found, centres):
        assert abs(dish.cx - cx) < 12 and abs(dish.cy - cy) < 12
        assert dish.inner == pytest.approx(inner) and inner <= dish.outer <= inner * core.RIM_RATIO * 1.1


def test_the_dishes_are_numbered_like_text_is_read():
    shuffled = [FOUR[3], FOUR[1], FOUR[0], FOUR[2]]
    found = core.find_dishes(dish_picture(shuffled, 190), 380)
    assert [d.number for d in found] == [1, 2, 3, 4]
    assert all(abs(d.cx - cx) < 15 and abs(d.cy - cy) < 15 for d, (cx, cy) in zip(found, FOUR))
    ragged = [(250, 250), (700, 310), (1150, 265), (280, 700)]           # rows that are not perfectly level
    order = core.find_dishes(dish_picture(ragged, 170), 340)
    assert all(abs(d.cx - cx) < 15 for d, (cx, _cy) in zip(order, [ragged[0], ragged[1], ragged[2], ragged[3]]))


@pytest.mark.parametrize("centre", [(1380, 466), (1330, 466), (20, 466), (700, 10), (700, 925), (30, 30), (1370, 890),
                                    (1440, 466)])
def test_a_dish_cut_by_the_edge_of_the_picture_is_found_from_the_rim_that_is_visible(centre):
    others = [(450, 466)] if centre[0] > 1000 else [(1000, 466)] if centre[0] < 100 else [(250, 466), (1150, 466)]
    found = core.find_dishes(dish_picture([centre] + others, 190), 380)
    cut = [d for d in found if d.cut]
    assert len(found) == 1 + len(others)                                              # none is lost or doubled
    assert len(cut) == 1 and not any(d.cut for d in found if d not in cut)
    assert abs(cut[0].cx - centre[0]) < 25 and abs(cut[0].cy - centre[1]) < 25          # the centre may be off the picture
    assert cut[0].inner == 190 and 185 <= cut[0].outer <= 235


def test_a_dish_that_is_only_a_sliver_in_the_picture_is_left_out():
    found = core.find_dishes(dish_picture([(700, 466), (1400 + 150, 466)], 190), 380)
    assert len(found) == 1 and not found[0].cut


def test_cut_dishes_are_numbered_with_the_others_in_reading_order():
    found = core.find_dishes(dish_picture([(1370, 250), (300, 250), (300, 700), (1000, 700)], 190), 380)
    assert [d.number for d in found] == [1, 2, 3, 4]
    assert [d.cut for d in found] == [False, True, False, False]
    assert found[1].cx > 1300


def test_things_that_are_not_dishes_are_not_found():
    assert core.find_dishes(dish_picture([], 190), 380) == []                         # an empty bench
    assert core.find_dishes(dish_picture([(700, 466)], 100), 380) == []              # a dish of another size
    square = np.full((H, W, 3), 70, np.uint8)
    cv2.rectangle(square, (300, 200), (700, 600), (200, 200, 200), -1)
    assert core.find_dishes(square, 380) == []                                         # a square is not round
    edge = np.full((H, W, 3), 70, np.uint8)
    cv2.rectangle(edge, (1000, 100), (1400, 700), (200, 200, 200), -1)
    assert core.find_dishes(edge, 380) == []                                           # nor is a block at the edge
    assert core.find_dishes(None, 380) == [] and core.find_dishes(square, 0) == []


def test_the_expected_size_is_the_calibrated_one_or_the_default_scaled_to_the_picture():
    shape = (H, W, 3)
    assert core.expected_dish_px(core.Calibration(380.0, W, H), shape) == 380.0
    assert core.expected_dish_px(core.Calibration(380.0, W, H), (100, 100, 3)) == pytest.approx(500.0 * 100 / W)
    assert core.expected_dish_px(None, (H // 2, W // 2, 3)) == pytest.approx(250.0)


def test_the_region_of_a_dish_is_its_inner_circle_a_little_wider():
    dish = core.find_dishes(dish_picture([(700, 466)], 190), 380)[0]
    region = core.dish_region((H, W, 3), dish)
    area = np.count_nonzero(region)
    assert area == pytest.approx(np.pi * (190 * core.REGION_MARGIN) ** 2, rel=0.02)
    assert region[466, 700] == 255 and region[0, 0] == 0 and region.shape == (H, W)


def test_finding_the_dishes_is_quick():
    import time
    img = dish_picture(SIX, 170)
    start = time.time()
    for _ in range(5):
        core.find_dishes(img, 340)
    assert (time.time() - start) / 5 < 0.5
