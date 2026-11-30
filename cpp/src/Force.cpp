#include <mpcd/Force.hpp>
#include <cmath>

namespace mpcd
{

double bondForce(double k, double distance, double bondLength)
{
    return k * (distance - bondLength);
}

void computeBondForces(Polymer& polymer)
{
    polymer.f.setZero();

    for (std::size_t i = 0; i < polymer.N - 1; ++i)
    {
        Eigen::Vector3d bond = polymer.vecDiffPBC(i, i + 1);
        double distance = bond.norm();
        Eigen::Vector3d direction = bond / distance;
        Eigen::Vector3d force = bondForce(polymer.k, distance, polymer.r0)*direction;

        polymer.f.row(i) += force.transpose();
        polymer.f.row(i + 1) -= force.transpose();
    }
}

void addWCAForces(Polymer& polymer)
{
    if (polymer.selfAvoidanceMode == SelfAvoidanceMode::Off)
        return;

    const double sigma = polymer.wcaSigma;
    const double epsilon = polymer.wcaEpsilon;
    const double cutoff = std::pow(2.0, 1.0 / 6.0) * sigma;
    const double cutoffSquared = cutoff * cutoff;

    for (std::size_t i = 0; i < polymer.N; ++i)
    {
        for (std::size_t j = i + 2; j < polymer.N; ++j)
        {
            Eigen::Vector3d dr = polymer.r.row(i).transpose() - polymer.r.row(j).transpose();

            for (Eigen::Index d = 0; d < 3; ++d)
                dr(d) -= polymer.box(d) * std::round(dr(d) / polymer.box(d));

            const double rSquared = dr.squaredNorm();

            if (rSquared == 0.0)
                throw std::runtime_error("Overlapping monomers in WCA potential");

            if (rSquared >= cutoffSquared)
                continue;

            const double invR2 = 1.0 / rSquared;
            const double sigma2OverR2 = sigma * sigma * invR2;
            const double sigma6OverR6 = sigma2OverR2 * sigma2OverR2 * sigma2OverR2;
            const double sigma12OverR12 = sigma6OverR6 * sigma6OverR6;

            const double forceFactor =
                24.0 * epsilon * invR2 *
                (2.0 * sigma12OverR12 - sigma6OverR6);

            const Eigen::Vector3d force = forceFactor * dr;

            polymer.f.row(i) += force.transpose();
            polymer.f.row(j) -= force.transpose();
        }
    }
}

void addBendingForces(Polymer& polymer)
{
    if (polymer.bendingStiffness == 0.0)
        return;

    const double kappa = polymer.bendingStiffness;

    for (std::size_t i = 1; i + 1 < polymer.N; ++i)
    {
        Eigen::Vector3d a = polymer.r.row(i).transpose() - polymer.r.row(i - 1).transpose();
        Eigen::Vector3d b = polymer.r.row(i + 1).transpose() - polymer.r.row(i).transpose();

        for (Eigen::Index d = 0; d < 3; ++d)
        {
            a(d) -= polymer.box(d) * std::round(a(d) / polymer.box(d));
            b(d) -= polymer.box(d) * std::round(b(d) / polymer.box(d));
        }

        const double lengthA = a.norm();
        const double lengthB = b.norm();

        if (lengthA == 0.0 || lengthB == 0.0)
            throw std::runtime_error("Zero-length bond in bending force");

        const Eigen::Vector3d u = a / lengthA;
        const Eigen::Vector3d v = b / lengthB;
        const double cosine = u.dot(v);

        const Eigen::Vector3d forceLeft = -kappa / lengthA * (v - cosine * u);
        const Eigen::Vector3d forceRight = kappa / lengthB * (u - cosine * v);
        const Eigen::Vector3d forceMiddle = -forceLeft - forceRight;

        polymer.f.row(i - 1) += forceLeft.transpose();
        polymer.f.row(i) += forceMiddle.transpose();
        polymer.f.row(i + 1) += forceRight.transpose();
    }
}

void computeForces(Polymer& polymer)
{
    computeBondForces(polymer);
    addWCAForces(polymer);
    addBendingForces(polymer);
}

}