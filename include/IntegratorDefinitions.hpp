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

// Returns a new integrator each time it is called.  Each bilinear form takes
// ownership of the integrators added to it, so forms never share one.
using IntegratorGenerator = std::function<mfem::BilinearFormIntegrator *()>;

struct FormIntegrators
{
   std::vector<IntegratorGenerator> Mj; // magnetics.mj, A(0,0)
   std::vector<IntegratorGenerator> G; // magnetics.g, A(1,0)
   std::vector<IntegratorGenerator> smallPressure; // fluids.smallPressure, A(3,3)

   // Further forms (G, K, B, etc.) to be added here...
};

// MFEM's integrators.
FormIntegrators MFEMOnlyIntegrators(const lmmhd::Parameters &params);