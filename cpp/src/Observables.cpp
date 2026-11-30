#include <mpcd/Observables.hpp>
#include <stdexcept>
#include <vector>

namespace mpcd 
{
double solventKineticEnergy(const System& system, bool removeCOM)
{
    Eigen::RowVector3d vCOM{0,0,0};
    if (removeCOM) 
        vCOM = system.v.colwise().mean();

    return 0.5 * system.m * (system.v.rowwise() - vCOM).rowwise().squaredNorm().sum();
}

double solventTemperature(const System& system, double kB, bool removeCOM)
{
    std::size_t dof = 3 * system.N;
    if (removeCOM)
        dof -= 3;
    double K =solventKineticEnergy(system, removeCOM);

    return 2*K/(dof * kB);
}

Eigen::Vector3d solventMomentum(const System& system)
{
    return system.m * system.v.colwise().sum().transpose();
}

double solventVelocityAutocorrelation(const System& system, const ParticleMatrix& referenceVelocities)
{
    if (referenceVelocities.rows() != system.v.rows() || referenceVelocities.cols() != system.v.cols())
        throw std::invalid_argument("Reference velocities have wrong shape");

    double correlation = 0.0;

    for (Eigen::Index i = 0; i < system.v.rows(); ++i)
        correlation += system.v.row(i).dot(referenceVelocities.row(i));

    return correlation/static_cast<double>(system.v.rows());
}

double diffusionCoefficientFromVacf(const SolventSamples& samples, double h, std::size_t maxLag)
{
    const auto& vacf = samples.averagedVelocityAutocorrelation;

    if (vacf.empty())
        throw std::invalid_argument("Averaged VACF samples are empty");

    const std::size_t lastLag = std::min(maxLag, vacf.size() - 1);

    double diffusion = h * vacf[0] / 6.0;

    for (std::size_t lag = 1; lag <= lastLag; ++lag)
        diffusion += h * vacf[lag] / 3.0;

    return diffusion;
}

double theoreticalSolventDiffusion(const System& system)
{
    const double nCells = std::ceil(system.box[0]/system.a)*std::ceil(system.box[1]/system.a)*std::ceil(system.box[2]/system.a);
    const double meanNc = static_cast<double>(system.N)/nCells;
    const double gamma = 2.0*(1.0 - std::cos(system.alpha))/(3.0*meanNc)*(std::exp(-meanNc) + meanNc - 1.0);

    return system.h*system.kBT/system.m*(1.0/gamma - 0.5);
}

double polymerKineticEnergy(const Polymer &polymer)
{
    return 0.5 * polymer.m * polymer.v.array().square().sum();
}

double polymerPotentialEnergy(const Polymer& polymer)
{
    if (polymer.N < 2)
        return 0.0;

    double energy = 0.0;
    for (std::size_t i = 0; i < polymer.N - 1; ++i)
    {
        double bondLength = polymer.distancePBC(i, i + 1);
        double extension = bondLength - polymer.r0;

        energy += 0.5 * polymer.k * extension * extension;
    }

    return energy
    + polymerWCAPotentialEnergy(polymer)
    + polymerBendingPotentialEnergy(polymer);
}

double polymerTotalEnergy(const Polymer& polymer)
{
    return polymerKineticEnergy(polymer) + polymerPotentialEnergy(polymer);
}

std::vector<double> polymerBondLengths(const Polymer& polymer)
{
    std::vector<double> lengths;
    if (polymer.N < 2)
        return lengths;

    lengths.reserve(polymer.N - 1);

    for (std::size_t i = 0; i < polymer.N - 1; ++i)
        lengths.push_back(polymer.distancePBC(i, i + 1));

    return lengths;
}

std::vector<Eigen::Vector3d> polymerBondVectors(const Polymer& polymer)
{
    std::vector<Eigen::Vector3d> vectors;
    if (polymer.N < 2)
        return vectors;

    vectors.reserve(polymer.N - 1);

    for (std::size_t i = 0; i < polymer.N - 1; ++i)
        vectors.push_back(polymer.vecDiffPBC(i, i + 1));

    return vectors;
}

double polymerAverageBondLength(const Polymer& polymer)
{
    if (polymer.N < 2)
        return 0.0;

    double sum = 0.0;
    for (std::size_t i = 0; i < polymer.N - 1; ++i)
        sum += polymer.distancePBC(i, i + 1);

    return sum/static_cast<double>(polymer.N - 1);
}

double polymerEndToEndDistance(const Polymer& polymer)
{
    const Polymer::ParticleMatrix positions = polymer.unwrappedPositions();
    return (positions.row(polymer.N - 1) - positions.row(0)).norm();
}

Eigen::Vector3d polymerMomentum(const Polymer& polymer)
{
    Eigen::Vector3d momentum = Eigen::Vector3d::Zero();

    for (std::size_t i = 0; i < polymer.N; ++i)
        momentum += polymer.m * polymer.v.row(i).transpose();

    return momentum;
}

double polymerMaxBondLength(const Polymer& polymer)
{
    if (polymer.N < 2)
        return 0.0;

    double maxLength = 0.0;

    for (std::size_t i = 0; i < polymer.N - 1; ++i)
    {
        const double length = polymer.distancePBC(i, i + 1);
        if (length > maxLength)
            maxLength = length;
    }

    return maxLength;
}

Eigen::Vector3d polymerCenterOfMass(const Polymer& polymer)
{
    const Polymer::ParticleMatrix positions = polymer.unwrappedPositions();
    return positions.colwise().mean();
}

Polymer::ParticleMatrix polymerPositionsRelativeToCenterOfMass(const Polymer& polymer)
{
    const Polymer::ParticleMatrix positions = polymer.unwrappedPositions();
    const Eigen::Vector3d centerOfMass = polymerCenterOfMass(polymer);

    return positions.rowwise() - centerOfMass.transpose();
}

Eigen::Matrix3d polymerGyrationTensor(const Polymer& polymer)
{
    const Polymer::ParticleMatrix relativePositions = polymerPositionsRelativeToCenterOfMass(polymer);

    return relativePositions.transpose() * relativePositions / static_cast<double>(polymer.N);
}

double coupledTotalEnergy(const System& system, const Polymer& polymer)
{
    return solventKineticEnergy(system) + polymerTotalEnergy(polymer);
}

double polymerRadiusOfGyration(const Polymer& polymer)
{
    const Eigen::Matrix3d gyrationTensor = polymerGyrationTensor(polymer);

    return std::sqrt(gyrationTensor.trace());
}

Eigen::Vector3d polymerGyrationEigenvalues(const Polymer& polymer)
{
    const Eigen::Matrix3d gyrationTensor = polymerGyrationTensor(polymer);
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> solver(gyrationTensor);

    return solver.eigenvalues();
}

double polymerWCAPotentialEnergy(const Polymer& polymer)
{
    if (polymer.selfAvoidanceMode == SelfAvoidanceMode::Off)
        return 0.0;

    const double sigma = polymer.wcaSigma;
    const double epsilon = polymer.wcaEpsilon;
    const double cutoff = std::pow(2.0, 1.0 / 6.0) * sigma;
    const double cutoffSquared = cutoff * cutoff;

    double energy = 0.0;

    for (std::size_t i = 0; i < polymer.N; ++i)
    {
        for (std::size_t j = i + 2; j < polymer.N; ++j)
        {
            Eigen::Vector3d dr = polymer.r.row(i).transpose() - polymer.r.row(j).transpose();

            for (Eigen::Index d = 0; d < 3; ++d)
                dr(d) -= polymer.box(d) * std::round(dr(d) / polymer.box(d));

            const double rSquared = dr.squaredNorm();

            if (rSquared >= cutoffSquared)
                continue;

            if (rSquared == 0.0)
                throw std::runtime_error("Overlapping monomers in WCA potential");

            const double sigma2OverR2 = sigma * sigma / rSquared;
            const double sigma6OverR6 = sigma2OverR2 * sigma2OverR2 * sigma2OverR2;
            const double sigma12OverR12 = sigma6OverR6 * sigma6OverR6;

            energy += 4.0 * epsilon * (sigma12OverR12 - sigma6OverR6) + epsilon;
        }
    }

    return energy;
}

double polymerBendingPotentialEnergy(const Polymer& polymer)
{
    if (polymer.bendingStiffness == 0.0)
        return 0.0;

    double energy = 0.0;

    for (std::size_t i = 1; i + 1 < polymer.N; ++i)
    {
        Eigen::Vector3d a =
            polymer.r.row(i).transpose() - polymer.r.row(i - 1).transpose();

        Eigen::Vector3d b =
            polymer.r.row(i + 1).transpose() - polymer.r.row(i).transpose();

        for (Eigen::Index d = 0; d < 3; ++d)
        {
            a(d) -= polymer.box(d) * std::round(a(d) / polymer.box(d));
            b(d) -= polymer.box(d) * std::round(b(d) / polymer.box(d));
        }

        const double lengthA = a.norm();
        const double lengthB = b.norm();

        if (lengthA == 0.0 || lengthB == 0.0)
            throw std::runtime_error("Zero-length bond in bending potential");

        const double cosine = a.dot(b) / (lengthA * lengthB);

        energy += polymer.bendingStiffness * (1.0 - cosine);
    }

    return energy;
}

std::vector<double> solventRelativeSpeeds(const System& system)
{
    const CellList cells = distributeToCells(system.r, system.box, system.a);

    const std::size_t nCells = cells.nx*cells.ny*cells.nz;

    std::vector<double> relativeSpeeds;
    relativeSpeeds.reserve(static_cast<std::size_t>(system.v.rows()));

    const double thermalVelocity = std::sqrt(system.kBT/system.m);

    for (std::size_t cellId = 0; cellId < nCells; ++cellId)
    {
        const std::size_t begin = cells.offsets[cellId];
        const std::size_t end = cells.offsets[cellId + 1];
        const std::size_t count = end - begin;

        if (count < 2)
            continue;

        Eigen::Vector3d v_com = Eigen::Vector3d::Zero();
        for (std::size_t k = begin; k < end; ++k)
        {
            const std::size_t i = cells.indices[k];
            v_com += system.v.row(i).transpose();
        }

        v_com /= static_cast<double>(count);

        for (std::size_t k = begin; k < end; ++k)
        {
            const std::size_t i = cells.indices[k];
            const Eigen::Vector3d dv = system.v.row(i).transpose() - v_com;
            relativeSpeeds.push_back(dv.norm() / thermalVelocity);
        }
    }

    return relativeSpeeds;
}

}