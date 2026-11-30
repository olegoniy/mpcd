
import numpy as np
import mpcd_cpp as mpcd
import pytest


def make_polymer(n):
    return mpcd.Polymer(
        n,
        np.array([10.0, 10.0, 10.0]),
        0.0001,
        0.25,
        1.0,
        100.0,
        0.75,
        42
    )


def enable_wca(polymer):
    polymer.setSelfAvoidance(
        mpcd.SelfAvoidanceMode.WCA,
        0.25,
        0.75
    )


def test_bond_forces_at_equilibrium():
    polymer = make_polymer(2)

    polymer.r[:] = [
        [4.00, 5.0, 5.0],
        [4.25, 5.0, 5.0]
    ]

    polymer.f[:] = 10.0
    mpcd.computeBondForces(polymer)

    np.testing.assert_allclose(polymer.f, 0.0, atol=1e-12)


def test_bond_forces_restore_stretched_bond():
    polymer = make_polymer(2)

    polymer.r[:] = [
        [4.0, 5.0, 5.0],
        [4.4, 5.0, 5.0]
    ]

    mpcd.computeBondForces(polymer)

    # F = k * (r - r0) = 100 * (0.4 - 0.25) = 15
    expected = [
        [15.0, 0.0, 0.0],
        [-15.0, 0.0, 0.0]
    ]

    np.testing.assert_allclose(polymer.f, expected, atol=1e-12)


def test_wca_off_does_not_modify_forces():
    polymer = make_polymer(3)

    polymer.r[:] = [
        [4.00, 5.0, 5.0],
        [5.00, 5.0, 5.0],
        [4.25, 5.0, 5.0]
    ]

    polymer.f[:] = 3.0
    mpcd.addWCAForces(polymer)

    np.testing.assert_allclose(polymer.f, 3.0, atol=1e-12)


def test_wca_excludes_bonded_pairs():
    polymer = make_polymer(2)

    polymer.r[:] = [
        [4.0, 5.0, 5.0],
        [4.2, 5.0, 5.0]
    ]

    enable_wca(polymer)
    polymer.f[:] = 0.0

    mpcd.addWCAForces(polymer)

    np.testing.assert_allclose(polymer.f, 0.0, atol=1e-12)


def test_wca_repulsion_and_momentum_conservation():
    polymer = make_polymer(3)

    polymer.r[:] = [
        [4.00, 5.0, 5.0],
        [5.00, 5.0, 5.0],
        [4.25, 5.0, 5.0]
    ]

    enable_wca(polymer)
    polymer.f[:] = 0.0

    mpcd.addWCAForces(polymer)

    # At r = sigma:
    # |F| = 24 * epsilon / sigma = 72
    expected = [
        [-72.0, 0.0, 0.0],
        [0.0, 0.0, 0.0],
        [72.0, 0.0, 0.0]
    ]

    np.testing.assert_allclose(polymer.f, expected, atol=1e-10)
    np.testing.assert_allclose(
        np.sum(polymer.f, axis=0),
        np.zeros(3),
        atol=1e-10
    )


def test_wca_zero_beyond_cutoff():
    polymer = make_polymer(3)

    polymer.r[:] = [
        [4.0, 5.0, 5.0],
        [5.0, 5.0, 5.0],
        [4.5, 5.0, 5.0]
    ]

    enable_wca(polymer)
    polymer.f[:] = 0.0

    mpcd.addWCAForces(polymer)

    np.testing.assert_allclose(polymer.f, 0.0, atol=1e-12)


def test_wca_across_periodic_boundary():
    polymer = make_polymer(3)

    polymer.r[:] = [
        [9.90, 5.0, 5.0],
        [5.00, 5.0, 5.0],
        [0.15, 5.0, 5.0]
    ]

    enable_wca(polymer)
    polymer.f[:] = 0.0

    mpcd.addWCAForces(polymer)

    expected = [
        [-72.0, 0.0, 0.0],
        [0.0, 0.0, 0.0],
        [72.0, 0.0, 0.0]
    ]

    np.testing.assert_allclose(polymer.f, expected, atol=1e-10)


def test_compute_forces_switches_between_modes():
    polymer = make_polymer(3)

    # Equilateral triangle: both bonded lengths are exactly r0,
    # while the non-bonded pair (0, 2) is also separated by r0.
    polymer.r[:] = [
        [4.000, 5.0, 5.0],
        [4.125, 5.0 + np.sqrt(3.0) / 8.0, 5.0],
        [4.250, 5.0, 5.0]
    ]

    # With self-avoidance disabled, all bond forces vanish.
    mpcd.computeForces(polymer)
    np.testing.assert_allclose(polymer.f, 0.0, atol=1e-10)

    # Enable excluded-volume repulsion.
    enable_wca(polymer)
    mpcd.computeForces(polymer)

    expected = [
        [-72.0, 0.0, 0.0],
        [0.0, 0.0, 0.0],
        [72.0, 0.0, 0.0]
    ]

    np.testing.assert_allclose(polymer.f, expected, atol=1e-10)

    # Disable it again: no residual WCA forces should remain.
    polymer.setSelfAvoidance(mpcd.SelfAvoidanceMode.Off)
    mpcd.computeForces(polymer)

    np.testing.assert_allclose(polymer.f, 0.0, atol=1e-10)

def test_wca_potential_energy():
    polymer = make_polymer(3)

    polymer.r[:] = [
        [4.000, 5.0, 5.0],
        [4.125, 5.0 + np.sqrt(3.0) / 8.0, 5.0],
        [4.250, 5.0, 5.0]
    ]

    ideal_energy = mpcd.polymerPotentialEnergy(polymer)
    np.testing.assert_allclose(ideal_energy, 0.0, atol=1e-12)

    enable_wca(polymer)

    total_energy = mpcd.polymerPotentialEnergy(polymer)

    # At r = sigma, U_WCA = epsilon = 0.75
    np.testing.assert_allclose(total_energy, 0.75, atol=1e-10)


def test_wca_potential_at_sigma():
    polymer = make_polymer(3)

    # Equilateral triangle with all sides equal to r0 = sigma.
    polymer.r[:] = [
        [4.000, 5.0, 5.0],
        [4.125, 5.0 + np.sqrt(3.0) / 8.0, 5.0],
        [4.250, 5.0, 5.0]
    ]

    # Bonds are at equilibrium; WCA is disabled.
    assert np.isclose(
        mpcd.polymerPotentialEnergy(polymer),
        0.0,
        atol=1e-12
    )

    enable_wca(polymer)

    # Only pair (0, 2) contributes.
    # U_WCA(sigma) = epsilon = 0.75
    assert np.isclose(
        mpcd.polymerPotentialEnergy(polymer),
        0.75,
        atol=1e-10
    )


def test_wca_potential_zero_beyond_cutoff():
    polymer = make_polymer(3)

    polymer.r[:] = [
        [4.0, 5.0, 5.0],
        [4.2, 5.0, 5.0],
        [4.5, 5.0, 5.0]
    ]

    # Non-bonded distance = 0.5 > cutoff ~ 0.281
    bond_energy = mpcd.polymerPotentialEnergy(polymer)

    enable_wca(polymer)

    assert np.isclose(
        mpcd.polymerPotentialEnergy(polymer),
        bond_energy,
        atol=1e-12
    )


def test_force_matches_negative_energy_gradient():
    polymer = make_polymer(3)

    polymer.r[:] = [
        [4.000, 5.0, 5.0],
        [4.125, 5.0 + np.sqrt(3.0) / 8.0, 5.0],
        [4.250, 5.0, 5.0]
    ]

    enable_wca(polymer)
    mpcd.computeForces(polymer)

    actual_forces = np.asarray(polymer.f).copy()
    numerical_forces = np.zeros_like(actual_forces)

    delta = 1e-6

    for i in range(polymer.N):
        for d in range(3):
            original = polymer.r[i, d]

            polymer.r[i, d] = original + delta
            energy_plus = mpcd.polymerPotentialEnergy(polymer)

            polymer.r[i, d] = original - delta
            energy_minus = mpcd.polymerPotentialEnergy(polymer)

            polymer.r[i, d] = original

            numerical_forces[i, d] = -(
                energy_plus - energy_minus
            ) / (2.0 * delta)

    np.testing.assert_allclose(
        actual_forces,
        numerical_forces,
        rtol=1e-5,
        atol=1e-5
    )


def test_wca_overlap_raises_error():
    polymer = make_polymer(3)

    polymer.r[:] = [
        [4.0, 5.0, 5.0],
        [5.0, 5.0, 5.0],
        [4.0, 5.0, 5.0]
    ]

    enable_wca(polymer)

    with pytest.raises(RuntimeError, match="Overlapping monomers"):
        mpcd.computeForces(polymer)

    with pytest.raises(RuntimeError, match="Overlapping monomers"):
        mpcd.polymerPotentialEnergy(polymer)

@pytest.mark.parametrize(
    ("sigma", "epsilon"),
    [
        (0.0, 0.75),
        (-0.25, 0.75),
        (0.25, 0.0),
        (0.25, -0.75),
        (float("nan"), 0.75),
        (0.25, float("inf")),
    ],
    ids=[
        "sigma-zero", "sigma-negative", "epsilon-zero",
        "epsilon-negative", "sigma-nan", "epsilon-infinite",
    ],
)

def test_invalid_wca_parameters_raise_value_error(sigma, epsilon):
    polymer = make_polymer(3)

    with pytest.raises(ValueError, match="WCA parameters"):
        polymer.setSelfAvoidance(mpcd.SelfAvoidanceMode.WCA, sigma, epsilon)


def test_wca_cutoff_exceeding_half_box_raises():
    polymer = make_polymer(3)

    # For L = 10, minimum-image pair forces require r_cut < L/2 = 5.
    # sigma = 5 gives r_cut = 2^(1/6) * 5 > 5.
    with pytest.raises(ValueError, match="minimum-image"):
        polymer.setSelfAvoidance(mpcd.SelfAvoidanceMode.WCA, 5.0, 0.75)


def test_zero_length_bond_raises_on_force_update():
    polymer = make_polymer(2)
    polymer.r[:] = [
        [4.0, 5.0, 5.0],
        [4.0, 5.0, 5.0],
    ]

    # Bond direction dr / |dr| is undefined for |dr| = 0.
    with pytest.raises(RuntimeError, match="Zero-length bond"):
        mpcd.computeForces(polymer)