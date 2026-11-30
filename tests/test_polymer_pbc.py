import numpy as np
import mpcd_cpp as mpcd

def test_wrap_positions_positive_crossing(polymer):
    polymer.r[0] = [10.2, 5.0, 5.0]

    polymer.wrapPositions()

    assert np.allclose(
        polymer.r[0],
        [0.2, 5.0, 5.0]
    )

    assert np.array_equal(
        polymer.images[0],
        [1, 0, 0]
    )


def test_wrap_positions_negative_crossing(polymer):
    polymer.r[0] = [-0.3, 5.0, 5.0]

    polymer.wrapPositions()

    assert np.allclose(
        polymer.r[0],
        [9.7, 5.0, 5.0]
    )

    assert np.array_equal(
        polymer.images[0],
        [-1, 0, 0]
    )


def test_wrap_positions_multiple_boxes(polymer):
    polymer.r[0] = [25.3, -20.1, 30.4]

    polymer.wrapPositions()

    assert np.allclose(
        polymer.r[0],
        [5.3, 9.9, 0.4]
    )

    assert np.array_equal(
        polymer.images[0],
        [2, -3, 3]
    )


def test_wrapping_twice_does_not_change_image(polymer):
    polymer.r[0] = [10.2, 5.0, 5.0]

    polymer.wrapPositions()

    first_images = np.asarray(
        polymer.images
    ).copy()

    polymer.wrapPositions()

    assert np.array_equal(
        polymer.images,
        first_images
    )


def test_unwrapped_positions_recover_original_coordinates(polymer):
    original = np.array([
        [10.2, -0.3, 20.1],
        [5.0, 5.0, 5.0]
    ])

    polymer.r[:2] = original

    polymer.wrapPositions()

    unwrapped = np.asarray(
        polymer.unwrappedPositions()
    )

    assert np.allclose(
        unwrapped[:2],
        original
    )

def make_polymer(n):
    box = np.array([10.0, 10.0, 10.0])

    return mpcd.Polymer(
        n,
        box,
        0.0001,
        0.25,
        1.0,
        100.0,
        0.75,
        42
    )


def test_wrap_positive_boundary_crossing():
    polymer = make_polymer(1)

    polymer.r[0] = [10.2, 5.0, 5.0]

    polymer.wrapPositions()

    assert np.allclose(
        polymer.r[0],
        [0.2, 5.0, 5.0],
        atol=1e-12
    )

    assert np.array_equal(
        polymer.images[0],
        [1, 0, 0]
    )


def test_wrap_negative_boundary_crossing():
    polymer = make_polymer(1)

    polymer.r[0] = [-0.3, 5.0, 5.0]

    polymer.wrapPositions()

    assert np.allclose(
        polymer.r[0],
        [9.7, 5.0, 5.0],
        atol=1e-12
    )

    assert np.array_equal(
        polymer.images[0],
        [-1, 0, 0]
    )


def test_wrap_multiple_box_crossings():
    polymer = make_polymer(1)

    polymer.r[0] = [25.3, -20.1, 30.4]

    polymer.wrapPositions()

    assert np.allclose(
        polymer.r[0],
        [5.3, 9.9, 0.4],
        atol=1e-12
    )

    assert np.array_equal(
        polymer.images[0],
        [2, -3, 3]
    )


def test_unwrapped_positions_reconstruct_original_coordinates():
    polymer = make_polymer(2)

    original = np.array([
        [10.2, -0.3, 20.1],
        [5.0, 5.0, 5.0]
    ])

    polymer.r[:] = original

    polymer.wrapPositions()

    unwrapped = np.asarray(
        polymer.unwrappedPositions()
    )

    assert np.allclose(
        unwrapped,
        original,
        atol=1e-12
    )


def test_second_wrap_without_motion_does_not_change_images():
    polymer = make_polymer(1)

    polymer.r[0] = [10.2, 5.0, 5.0]

    polymer.wrapPositions()

    images_before = np.asarray(
        polymer.images
    ).copy()

    polymer.wrapPositions()

    assert np.array_equal(
        polymer.images,
        images_before
    )

def test_md_step_updates_images_when_crossing_boundary():
    polymer = make_polymer(1)

    polymer.r[0] = [9.9, 5.0, 5.0]
    polymer.v[0] = [2.0, 0.0, 0.0]
    polymer.f[0] = [0.0, 0.0, 0.0]

    initial_unwrapped = np.asarray(
        polymer.unwrappedPositions()
    ).copy()

    mpcd.runPolymer(
        polymer,
        1000,
        0,
        0,
        0
    )

    final_unwrapped = np.asarray(
        polymer.unwrappedPositions()
    )

    assert polymer.r[0, 0] >= 0.0
    assert polymer.r[0, 0] < polymer.box[0]

    assert polymer.images[0, 0] > 0

    assert final_unwrapped[0, 0] > initial_unwrapped[0, 0]


def test_md_step_tracks_unwrapped_position_across_boundary():
    polymer = make_polymer(1)

    polymer.r[0] = [9.9, 5.0, 5.0]
    polymer.v[0] = [2.0, 0.0, 0.0]
    polymer.f[0] = [0.0, 0.0, 0.0]

    steps = 1000

    mpcd.runPolymer(
        polymer,
        steps,
        0,
        0,
        0
    )

    unwrapped = np.asarray(
        polymer.unwrappedPositions()
    )

    expected_x = 9.9 + 2.0 * steps * polymer.dt

    assert np.isclose(
        unwrapped[0, 0],
        expected_x,
        atol=1e-10
    )

    assert np.isclose(
        polymer.r[0, 0],
        expected_x % polymer.box[0],
        atol=1e-10
    )

    assert polymer.images[0, 0] == 1

def test_end_to_end_distance_is_sampled_correctly_across_pbc():
    polymer = make_polymer(3)

    polymer.r[:] = np.array([
        [9.80, 5.0, 5.0],
        [10.05, 5.0, 5.0],
        [10.30, 5.0, 5.0]
    ])

    polymer.v[:] = 0.0
    polymer.f[:] = 0.0
    polymer.wrapPositions()

    samples = mpcd.runPolymer(
        polymer,
        1,
        1,
        0,
        0
    )

    assert len(samples.endToEndDistance) > 0

    assert np.isclose(
        samples.endToEndDistance[-1],
        0.5,
        atol=1e-12
    )

def test_end_to_end_distance_without_boundary():
    polymer = make_polymer(3)

    polymer.r[:] = np.array([
        [4.00, 5.0, 5.0],
        [4.25, 5.0, 5.0],
        [4.50, 5.0, 5.0]
    ])

    polymer.v[:] = 0.0
    polymer.f[:] = 0.0

    samples = mpcd.runPolymer(
        polymer,
        1,
        1,
        0,
        0
    )

    assert np.isclose(
        samples.endToEndDistance[-1],
        0.5,
        atol=1e-12
    )

def test_end_to_end_distance_across_periodic_boundary():
    polymer = make_polymer(3)

    polymer.r[:] = np.array([
        [9.80, 5.0, 5.0],
        [10.05, 5.0, 5.0],
        [10.30, 5.0, 5.0]
    ])

    polymer.v[:] = 0.0
    polymer.f[:] = 0.0

    polymer.wrapPositions()

    samples = mpcd.runPolymer(
        polymer,
        1,
        1,
        0,
        0
    )

    assert np.isclose(
        samples.endToEndDistance[-1],
        0.5,
        atol=1e-12
    )

def test_end_to_end_distance_across_periodic_boundary():
    polymer = make_polymer(3)

    polymer.r[:] = np.array([
        [9.80, 5.0, 5.0],
        [10.05, 5.0, 5.0],
        [10.30, 5.0, 5.0]
    ])

    polymer.v[:] = 0.0
    polymer.f[:] = 0.0

    polymer.wrapPositions()

    assert polymer.images[0, 0] == 0
    assert polymer.images[1, 0] == 1
    assert polymer.images[2, 0] == 1

    samples = mpcd.runPolymer(polymer, 1, 1, 0, 0)

    assert np.isclose(
        samples.endToEndDistance[-1],
        0.5,
        atol=1e-12
    )

def test_linear_initialization_preserves_unwrapped_geometry():
    polymer = make_polymer(100)

    polymer.initPositionsLinear()

    positions = np.asarray(polymer.unwrappedPositions())

    unwrappedBonds = positions[1:] - positions[:-1]
    unwrappedLengths = np.linalg.norm(unwrappedBonds, axis=1)

    pbcLengths = np.asarray(
        mpcd.polymerBondLengths(polymer)
    )

    assert np.allclose(
        unwrappedLengths,
        pbcLengths,
        atol=1e-12
    )

def test_linear_initialization_resets_previous_images():
    dirtyPolymer = make_polymer(20)
    cleanPolymer = make_polymer(20)

    dirtyPolymer.r[0] = [25.0, 5.0, 5.0]
    dirtyPolymer.wrapPositions()

    assert dirtyPolymer.images[0, 0] == 2

    dirtyPolymer.initPositionsLinear()
    cleanPolymer.initPositionsLinear()

    assert np.allclose(
        dirtyPolymer.r,
        cleanPolymer.r,
        atol=1e-12
    )

    assert np.array_equal(
        dirtyPolymer.images,
        cleanPolymer.images
    )

    assert np.allclose(
        dirtyPolymer.unwrappedPositions(),
        cleanPolymer.unwrappedPositions(),
        atol=1e-12
    )