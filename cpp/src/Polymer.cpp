#include <mpcd/Polymer.hpp>
#include <stdexcept>

#include <cmath>
#include <random>

namespace mpcd
{


void Polymer::initPositionsRandomWalk(double minDistance)
{
    if (!std::isfinite(minDistance) || minDistance < 0.0)
        throw std::invalid_argument("Invalid minimum distance");

    if (minDistance > 0.0 && minDistance >= 0.5 * box.minCoeff())
        throw std::invalid_argument("Minimum distance too large for PBC");

    r.setZero();
    images.setZero();

    std::uniform_real_distribution<double> unit(0.0, 1.0);
    std::uniform_real_distribution<double> bondScale(0.95, 1.05);

    r(0, 0) = unit(rng) * box(0);
    r(0, 1) = unit(rng) * box(1);
    r(0, 2) = unit(rng) * box(2);

    constexpr std::size_t maxAttempts = 10000;
    const double minDistanceSquared = minDistance * minDistance;

    for (std::size_t i = 1; i < N; ++i)
    {
        bool accepted = false;

        for (std::size_t attempt = 0; attempt < maxAttempts; ++attempt)
        {
            const Eigen::Vector3d direction = randomUnitVector();
            const Eigen::Vector3d step = r0 * direction * bondScale(rng);

            const Eigen::Vector3d candidate =
                r.row(i - 1).transpose() + step;

            bool valid = true;

            if (minDistance > 0.0)
            {
                // Exclude the directly bonded neighbour i-1.
                for (std::size_t j = 0; j + 1 < i; ++j)
                {
                    Eigen::Vector3d dr =
                        candidate - r.row(j).transpose();

                    for (Eigen::Index d = 0; d < 3; ++d)
                    {
                        dr(d) -= box(d) * std::round(dr(d) / box(d));
                    }

                    if (dr.squaredNorm() < minDistanceSquared)
                    {
                        valid = false;
                        break;
                    }
                }
            }

            if (valid)
            {
                r.row(i) = candidate.transpose();
                accepted = true;
                break;
            }
        }

        if (!accepted)
        {
            throw std::runtime_error(
                "Failed to generate random walk without overlaps"
            );
        }
    }

    wrapPositions();
}



void Polymer::initPositionsLinear()
{
    r.setZero();
    images.setZero();

    std::uniform_real_distribution<double> unit(0.0, 1.0);
    std::uniform_real_distribution<double> bondScale(0.95, 1.05);

    r(0, 0) = unit(rng) * box(0);
    r(0, 1) = unit(rng) * box(1);
    r(0, 2) = unit(rng) * box(2);

    const Eigen::Vector3d direction = randomUnitVector();
    const Eigen::Vector3d step = r0 * direction;

    for (std::size_t i = 1; i < N; ++i)
    {
        const Eigen::Vector3d newPosition = r.row(i - 1).transpose() + step * bondScale(rng);
        r.row(i) = newPosition.transpose();
    }

    wrapPositions();
}

void Polymer::initVelocitiesNormal()
{
    const double sigma = std::sqrt(kBT / m);
    std::normal_distribution<double> normal(0.0, sigma);

    for (std::size_t i = 0; i < N; ++i)
    {
        v(i, 0) = normal(rng);
        v(i, 1) = normal(rng);
        v(i, 2) = normal(rng);
    }
}

void Polymer::removeDrift()
{
    Eigen::RowVector3d meanVelocity = v.colwise().mean();
    v.rowwise() -= meanVelocity;
}

Eigen::Vector3d Polymer::vecDiffPBC(std::size_t idx1, std::size_t idx2) const
{
    Eigen::Vector3d vecDiff = r.row(idx2).transpose() - r.row(idx1).transpose();
    vecDiff -= (box.array() * (vecDiff.array() / box.array()).round()).matrix();
    return vecDiff;
}

double Polymer::distancePBC(std::size_t idx1, std::size_t idx2) const
{
    return vecDiffPBC(idx1, idx2).norm();
}

void Polymer::wrapAllPositionsPBC()
{
    for (std::size_t i = 0; i < N; ++i)
    {
        Eigen::Vector3d position = r.row(i).transpose();
        position = wrapPositionPBC(position);
        r.row(i) = position.transpose();
    }
}

Eigen::Vector3d Polymer::wrapPositionPBC(const Eigen::Vector3d& position) const
{
    Eigen::Vector3d wrapped = position;

    for (int d = 0; d < 3; ++d)
    {
        wrapped(d) = std::fmod(wrapped(d), box(d));
        if (wrapped(d) < 0.0)
            wrapped(d) += box(d);
    }

    return wrapped;
}

void Polymer::scaleVelocities(double factor)
{
    v *= factor;
}   

void Polymer::setVelocities(const ParticleMatrix& velocities)
{
    if (velocities.rows() != v.rows() || velocities.cols() != 3)
        throw std::invalid_argument("Velocity matrix must have shape (N, 3)"); 

    v = velocities;
}

void Polymer::wrapPositions()
{
    for (Eigen::Index i = 0; i < r.rows(); ++i)
    {
        for (Eigen::Index d = 0; d < 3; ++d)
        {
            const long long crossing = static_cast<long long>(std::floor(r(i, d) / box(d)));

            images(i, d) += crossing;
            r(i, d) -= crossing * box(d);
        }
    }
}

Polymer::ParticleMatrix Polymer::unwrappedPositions() const
{
    ParticleMatrix positions = r;

    for (Eigen::Index i = 0; i < r.rows(); ++i)
    {
        for (Eigen::Index d = 0; d < 3; ++d)
            positions(i, d) += images(i, d) * box(d);
    }

    return positions;
}

Eigen::Vector3d Polymer::randomUnitVector()
{
    std::normal_distribution<double> normal(0.0, 1.0);

    Eigen::Vector3d v(
        normal(rng),
        normal(rng),
        normal(rng)
    );

    return v.normalized();
}

void Polymer::setBendingStiffness(double kappa)
{
    if (!std::isfinite(kappa) || kappa < 0.0)
        throw std::invalid_argument("Bending stiffness must be finite and non-negative");

    bendingStiffness = kappa;
}

}