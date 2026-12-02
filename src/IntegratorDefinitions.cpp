#include "IntegratorDefinitions.hpp"

#include <algorithm>
#include <memory>

FormIntegrators MFEMOnlyIntegrators(const lmmhd::Parameters & parameters)
{
   FormIntegrators integrators;

   // Mj, coefficient 1, A(0,0).
   auto mj_coeff = std::make_shared<mfem::ConstantCoefficient>(1.0);
   integrators.Mj.push_back([mj_coeff]() { return new mfem::VectorFEMassIntegrator(*mj_coeff); });

   // G, coefficient -1, A(1,0).
   auto g_coeff = std::make_shared<mfem::ConstantCoefficient>(-1.0);
   integrators.G.push_back([g_coeff]() { return new mfem::MixedScalarDivergenceIntegrator(*g_coeff); });

   // smallPressure Integrator, coefficient 1e-12, A(3,3).
   auto smallPressure_coeff = std::make_shared<mfem::ConstantCoefficient>(1e-12);
   integrators.smallPressure.push_back([smallPressure_coeff]() { return new mfem::MassIntegrator(*smallPressure_coeff); });

   // Add other integrators here...

   return integrators;
}