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

   // Fu, viscous term 1/Re (grad v, grad v'), A(2,2).
   // The velocity mass, convection and outflow terms stay in LmmhdOperator.
   auto reciprocalReCoeff = std::make_shared<mfem::ConstantCoefficient>(parameters.physics.reciprocalRe());
   integrators.Fu.push_back([reciprocalReCoeff]() { return new mfem::VectorDiffusionIntegrator(*reciprocalReCoeff); });

   // K, (d, B x v') written as (-B x d, v'), A(2,0).
   mfem::Vector minus_B(3);
   for (int i = 0; i < 3; i++) { minus_B(i) = -parameters.physics.B[i]; }
   auto k_coeff = std::make_shared<CrossProductMatrixCoefficient>(minus_B);
   integrators.K.push_back([k_coeff]() { return new mfem::VectorFEMassIntegrator(*k_coeff); });

   // B, coefficient -1, A(3,2).
   auto b_coeff = std::make_shared<mfem::ConstantCoefficient>(-1.0);
   integrators.B.push_back([b_coeff]() { return new mfem::VectorDivergenceIntegrator(*b_coeff); });

   // smallPressure Integrator, coefficient 1e-12, A(3,3).
   auto smallPressure_coeff = std::make_shared<mfem::ConstantCoefficient>(1e-12);
   integrators.smallPressure.push_back([smallPressure_coeff]() { return new mfem::MassIntegrator(*smallPressure_coeff); });

   // Add other integrators here...

   return integrators;
}