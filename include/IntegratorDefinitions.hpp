#pragma once

// Integrators supplied to the LMMHD operator from outside, one
// list per bilinear form.  The standalone solver uses the library's own
// integrators (MFEMOnlyIntegrators) whereas the MOOSE app replaces some of them
// with integrators created by MOOSE kernels.

#include "mfem.hpp"

#include <functional>
#include <ostream>
#include <vector>

#include "parameters.hpp"
#include "CrossProductMatrixCoefficient.hpp"

// Returns a new integrator each time it is called.  Each bilinear form takes
// ownership of the integrators added to it, so forms never share one.
using IntegratorGenerator = std::function<mfem::BilinearFormIntegrator *()>;

struct FormIntegrators
{
   std::vector<IntegratorGenerator> Mj; // magnetics.mj, A(0,0)
   std::vector<IntegratorGenerator> G; // magnetics.g, A(1,0)
   std::vector<IntegratorGenerator> Fu; // fluids.fu spatial terms (viscous), A(2,2)
   std::vector<IntegratorGenerator> K; // coupling.k, A(2,0)
   std::vector<IntegratorGenerator> B; // fluids.b, A(3,2)
   std::vector<IntegratorGenerator> smallPressure; // fluids.smallPressure, A(3,3)
};

// MFEM's integrators.
FormIntegrators MFEMOnlyIntegrators(const lmmhd::Parameters &params);