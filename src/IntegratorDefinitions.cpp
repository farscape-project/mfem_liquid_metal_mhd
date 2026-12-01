#include "IntegratorDefinitions.hpp"

#include <algorithm>
#include <memory>

FormIntegrators MFEMOnlyIntegrators(const lmmhd::Parameters & parameters)
{
   FormIntegrators integrators;

   // Mj: (j, v), coefficient 1.
   auto mj_coeff = std::make_shared<mfem::ConstantCoefficient>(1.0);
   integrators.Mj.push_back([mj_coeff]() { return new mfem::VectorFEMassIntegrator(*mj_coeff); });

   // Add other integrators here...

   return integrators;
}