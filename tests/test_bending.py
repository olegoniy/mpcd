
import numpy as np
import pytest
import mpcd_cpp as mpcd


def make_polymer():
    return mpcd.Polymer(
        3,
        np.array([10.0, 10.0, 10.0]),
        0.0001,
        0.25,
        1.0,
        100.0,
        0.75,
        42
    )


@pytest.mark.parametrize(
    "positions, expected_energy",
    [
        (
            [[4.00, 5.00, 5.0],
             [4.25, 5.00, 5.0],
             [4.50, 5.00, 5.0]],
            0.0
        ),
        (
            [[4.00, 5.00, 5.0],
             [4.25, 5.00, 5.0],
             [4.25, 5.25, 5.0]],
            3.0
        ),
        (
            [[4.00, 5.00, 5.0],
             [4.25, 5.00, 5.0],
             [4.00, 5.00, 5.0]],
            6.0
        )
    ]
)
def test_bending_energy(positions, expected_energy):
    polymer = make_polymer()
    polymer.r[:] = positions
    polymer.setBendingStiffness(3.0)

    # All bonded distances equal r0.
    # WCA is disabled by default.
    energy = mpcd.polymerPotentialEnergy(polymer)

    assert np.isclose(energy, expected_energy, atol=1e-12)


def test_bending_disabled():
    polymer = make_polymer()

    polymer.r[:] = [
        [4.00, 5.00, 5.0],
        [4.25, 5.00, 5.0],
        [4.25, 5.25, 5.0]
    ]

    polymer.setBendingStiffness(0.0)
    mpcd.computeForces(polymer)

    np.testing.assert_allclose(polymer.f, 0.0, atol=1e-12)
    assert np.isclose(
        mpcd.polymerPotentialEnergy(polymer),
        0.0,
        atol=1e-12
    )


def test_straight_chain_has_zero_bending_force():
    polymer = make_polymer()

    polymer.r[:] = [
        [4.00, 5.0, 5.0],
        [4.25, 5.0, 5.0],
        [4.50, 5.0, 5.0]
    ]

    polymer.setBendingStiffness(3.0)
    mpcd.computeForces(polymer)

    np.testing.assert_allclose(polymer.f, 0.0, atol=1e-12)


def test_bending_force_matches_energy_gradient():
    polymer = make_polymer()

    polymer.r[:] = [
        [4.00, 5.00, 5.0],
        [4.25, 5.00, 5.0],
        [4.40, 5.20, 5.0]
    ]

    polymer.setBendingStiffness(3.0)
    mpcd.computeForces(polymer)

    actual = np.asarray(polymer.f).copy()
    numerical = np.zeros_like(actual)
    delta = 1e-6

    for i in range(polymer.N):
        for d in range(3):
            original = polymer.r[i, d]

            polymer.r[i, d] = original + delta
            energy_plus = mpcd.polymerPotentialEnergy(polymer)

            polymer.r[i, d] = original - delta
            energy_minus = mpcd.polymerPotentialEnergy(polymer)

            polymer.r[i, d] = original

            numerical[i, d] = -(energy_plus - energy_minus) / (2 * delta)

    np.testing.assert_allclose(
        actual,
        numerical,
        rtol=1e-5,
        atol=1e-5
    )


def test_bending_conserves_total_momentum():
    polymer = make_polymer()

    polymer.r[:] = [
        [4.00, 5.00, 5.0],
        [4.25, 5.00, 5.0],
        [4.40, 5.20, 5.0]
    ]

    polymer.setBendingStiffness(3.0)
    mpcd.computeForces(polymer)

    np.testing.assert_allclose(
        np.sum(polymer.f, axis=0),
        np.zeros(3),
        atol=1e-10
    )


@pytest.mark.parametrize("kappa", [-1.0, np.nan, np.inf, -np.inf])
def test_invalid_bending_stiffness(kappa):
    polymer = make_polymer()

    with pytest.raises(ValueError):
        polymer.setBendingStiffness(kappa)


def test_bending_across_periodic_boundary():
    polymer = make_polymer()

    polymer.r[:] = [
        [9.75, 5.00, 5.0],
        [0.00, 5.00, 5.0],
        [0.00, 5.25, 5.0]
    ]

    polymer.setBendingStiffness(3.0)

    assert np.isclose(
        mpcd.polymerPotentialEnergy(polymer),
        3.0,
        atol=1e-12
    )
