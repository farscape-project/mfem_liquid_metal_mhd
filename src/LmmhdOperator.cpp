#include "LmmhdOperator.hpp"

using namespace mfem;

LmmhdOperator::LmmhdOperator(Array<ParFiniteElementSpace *> &fes,
                            BoundaryConditions &bcs_,
                            Array<int> &offsets,
                            int dim_,
                            const lmmhd::Parameters &params_,
                            const FormIntegrators &integrators_,
                            Logger &logger_)
   : TimeDependentOperator(OperatorSize(fes)),
      params(params_),
      integrators(integrators_),
      block_trueOffsets(offsets),
      magnetics(fes[0],fes[1]),
      fluids(fes[2],fes[3]),
      coupling(fes[0],fes[2]),
      liprec(fes[0],fes[1],fes[2],fes[3]),
      rj(fes[0]),
      rphi(fes[1]),
      ru(fes[2]),
      rp(fes[3]),
      dim(dim_),
      logger(logger_),
      potential_mean_remover(*fes[1]),
      pressure_mean_remover(*fes[3])
   {
   // Sets up the linear system for the coupled MHD solve:
   //
   //       [  Mj    G^T    K^T       0   ] [ xj    ]   [ rj   ]
   //       [  G     0      0         0   ] [ xphi  ]   [ rphi ]
   //       [ -K     0      Fk       B^T  ] [ xubar ] = [ ru   ]
   //       [  0     0      B         0   ] [ xp    ]   [ rp   ]
   //
   // where:
   //   - Mj    : current-density bilinear form: (d,d')
   //   - G     : coupling between current and electric potential: -(div d, phi)
   //   - K     : coupling between current and velocity: (d, B x v')
   //   - Fk    : velocity bilinear form: 2/Tau (v, v') + O(u*_n; v, v') + A_AL(v, v')
   //   - B     : coupling between velocity and pressure: -(div v, q)

   fes.Copy(spaces);

   lmmhd_solver = new FGMRESSolver(spaces[0]->GetComm());
   lmmhd_solver->SetRelTol(params.solver.rel_tol);
   lmmhd_solver->SetAbsTol(params.solver.abs_tol);
   lmmhd_solver->SetMaxIter(params.solver.max_iter);
   lmmhd_solver->SetPrintLevel(1);
   lmmhd_solver->SetKDim(50);
   lmmhd_solver->iterative_mode = false;

   // Add monitoring for output to log file.
   fgmres_monitor = new FGMRESLogMonitor(logger);
   lmmhd_solver->SetMonitor(*fgmres_monitor);

   //prec_ortho_solver = new OrthoSolver(spaces[0]->GetComm());

   //ess_bdr.Copy(ess_bdr_marker);
   Array<Array<int> *> markers = bcs_.EssentialMarkers();
   markers.Copy(ess_bdr_marker);

   X = new BlockVector(block_trueOffsets);
   Xn_1 = new BlockVector(block_trueOffsets);
   RHS = new BlockVector(block_trueOffsets);
   *X = 0.0;
   *Xn_1 = 0.0;
   *RHS = 0.0;

   A = new BlockOperator(block_trueOffsets);

   // Set Dirichlet boundary condition functions (not time-dependent).
   currentD_DBC = new VectorFunctionCoefficient(dim, currentD_dbc_vec_func);
   electPot_DBC = new FunctionCoefficient(electPot_dbc);
   pressure_DBC = new FunctionCoefficient(pressure_dbc);

   zeroCoeff = new ConstantCoefficient(0.0);
   oneCoeff = new ConstantCoefficient(1.0);
   vectorZeroCoeff = new VectorFunctionCoefficient(dim, zero_func);

   //velocity_DBC = &velocity_dbc;
   MFEM_VERIFY(bcs_.velocity, "BoundaryConditions: velocity Dirichlet data not set");
   velocity_DBC = bcs_.velocity.get();
   //velocity_DBC = new VectorFunctionCoefficient(dim, velocity_dbc_vec_func);

   // Set up magnetic field vector B.
   B = new Vector(dim);
   *B = 0.0;
   for (int i = 0; i < 3; i++)
   {
      (*B)(i) = params.physics.B[i];
   }

   /// Set up coefficients for f bilinear forms in Update. 
   // Set up Matrix coefficient for the integrator (Kv, Kv') where 
   // Kv = B x v for fk in preconditioner.
   DenseMatrix BxVBxV(dim);
   real_t Bnorm2 = (*B) * (*B);
   // Build M = |B|^2 I - B B^T (equivalent to K where K(v) = (B x v, B x v') ).
   for (int i = 0; i < dim; i++)
   {
      for (int j = 0; j < dim; j++)
         BxVBxV(i,j) = (i == j ? Bnorm2 : 0.0) - (*B)(i) * (*B)(j);
   }
   DenseMatrix kappaBxVBxV(dim);
   kappaBxVBxV = BxVBxV;
   kappaBxVBxV *= params.physics.kappa;
   fkBxVBxVcoeff = new MatrixConstantCoefficient(kappaBxVBxV);

   massCoeffValue = 1.0 / (params.time.theta * params.time.dt);
   fMassCoeff = new ConstantCoefficient(massCoeffValue);
   fReciprocalReCoeff = new ConstantCoefficient(params.physics.reciprocalRe());
   alphaCoeff = new ConstantCoefficient(params.physics.alpha);


   /// Set up RHS linear forms.
   // Set up rhs for velocity solve.
   ru.AddDomainIntegrator(new VectorDomainLFIntegrator(*vectorZeroCoeff));
   ru.Assemble();

   // Set up rhs for pressure solve.
   rp.AddDomainIntegrator(new DomainLFIntegrator(*zeroCoeff));
   rp.Assemble();

   // Set up rhs for current density solve.
   rj.AddDomainIntegrator(new VectorFEDomainLFIntegrator(*vectorZeroCoeff));
   rj.Assemble();

   // Set up rhs for electric potential solve.
   rphi.AddDomainIntegrator(new DomainLFIntegrator(*zeroCoeff));
   rphi.Assemble();

   // Dirichlet boundary conditions.
   spaces[0]->GetEssentialTrueDofs(*ess_bdr_marker[0], ess_tdof_j);
   spaces[1]->GetEssentialTrueDofs(*ess_bdr_marker[1], ess_tdof_phi);
   spaces[2]->GetEssentialTrueDofs(*ess_bdr_marker[2], ess_tdof_u);
   spaces[3]->GetEssentialTrueDofs(*ess_bdr_marker[3], ess_tdof_p);

   // Set up grid functions.
   j_gf.SetSpace(spaces[0]);
   phi_gf.SetSpace(spaces[1]);
   u_gf.SetSpace(spaces[2]);
   p_gf.SetSpace(spaces[3]);
   j_gf = 0.0; phi_gf = 0.0; u_gf = 0.0; p_gf = 0.0;

   // Midpoint grid function.
   ubar_gf.SetSpace(spaces[2]);
   ubar_gf = 0.0;

   // Set up grid function history.
   u_gf_n_1.SetSpace(spaces[2]);
   u_gf_n_2.SetSpace(spaces[2]);
   u_gf_n_1 = 0.0;
   u_gf_n_2 = 0.0;

   j_gf_n_1.SetSpace(spaces[0]);
   phi_gf_n_1.SetSpace(spaces[1]);
   p_gf_n_1.SetSpace(spaces[3]);
   j_gf_n_1 = 0.0;
   phi_gf_n_1 = 0.0;
   p_gf_n_1 = 0.0;

   // Coefficient for u_n_1.
   velocity_n_1_Coeff = new VectorGridFunctionCoefficient(&u_gf_n_1);

   // ubar boundary condition:
   // ubar_n = 0.5 * (g + u_n_1).
   velocity_bar_DBC = new VectorSumCoefficient(*velocity_DBC, *velocity_n_1_Coeff, params.time.theta, 1.0 - params.time.theta);

   // Project BCs onto grid functions.
   j_gf.ProjectBdrCoefficientNormal(*currentD_DBC, *ess_bdr_marker[0]);
   phi_gf.ProjectBdrCoefficient(*electPot_DBC, *ess_bdr_marker[1]);
   u_gf.ProjectBdrCoefficient(*velocity_DBC, *ess_bdr_marker[2]);
   ubar_gf.ProjectBdrCoefficient(*velocity_bar_DBC, *ess_bdr_marker[2]);
   p_gf.ProjectBdrCoefficient(*pressure_DBC, *ess_bdr_marker[3]);

   // Initial condition u^0: zero in the interior, Dirichlet BC on the
   // boundary.  The history should hold u^0 so that the first midpoint step uses
   // ubar_bc = 0.5 (g + u^0) = g and u^1 = 2 ubar - u^0.
   u_gf_n_1 = u_gf;
   u_gf_n_2 = u_gf;
   ubar_gf.ProjectBdrCoefficient(*velocity_bar_DBC, *ess_bdr_marker[2]);

   ustar_gf = new ParGridFunction(spaces[2]);
   ustar_gf->ProjectBdrCoefficient(*velocity_DBC, *ess_bdr_marker[2]); // Project BC on first time-step.
   ustar_coef = std::make_unique<VectorGridFunctionCoefficient>(ustar_gf);

   // Mixed bilinear form for velocity and pressure coupling.
   //bCoeff = new ConstantCoefficient(-1.0);
   //fluids.b.AddDomainIntegrator(new VectorDivergenceIntegrator(*bCoeff));
   for (const auto &make : integrators.B) { fluids.b.AddDomainIntegrator(make()); }
   fluids.b.Assemble();
   fluids.b.Finalize();

   // Version for divergence check (un-elimineated).
   BFullMat = fluids.b.ParallelAssemble();

   // Bilinear form for current density.
   mjCoeff = new ConstantCoefficient(1.0);
   //magnetics.mj.AddDomainIntegrator(new VectorFEMassIntegrator(*mjCoeff));
   for (const auto &make : integrators.Mj) { magnetics.mj.AddDomainIntegrator(make()); }
   magnetics.mj.Assemble();
   magnetics.mj.Finalize();

   // Mixed bilinear form for current density and electric potential coupling.
   //gCoeff = new ConstantCoefficient(-1.0);
   //magnetics.g.AddDomainIntegrator(new MixedScalarDivergenceIntegrator(*gCoeff));
   for (const auto &make : integrators.G) { magnetics.g.AddDomainIntegrator(make()); }
   magnetics.g.Assemble();
   magnetics.g.Finalize();

   // Mixed bilinear form for current density and velocity coupling.
   // VectorFEMassIntegrator(lambda) applies (lambda d, v').  In order to 
   // apply (d, B x v') we rearrange the identity to (-B x d, v') using the 
   // identities a . (b x c) = c . (a x b) and (a x b) = - (b x a).
   /*kCoeffVec = new Vector(dim);
   *kCoeffVec = 0.0;
   *kCoeffVec -= *B;
   kCoeff = new CrossProductMatrixCoefficient(*kCoeffVec);
   coupling.k.AddDomainIntegrator(new VectorFEMassIntegrator(*kCoeff));*/
   for (const auto &make : integrators.K) { coupling.k.AddDomainIntegrator(make()); }
   coupling.k.Assemble();
   coupling.k.Finalize();

   // Keep an un-eliminated copy of K^T for moving the contribution from the velocity Dirichlet
   // contribution to the RHS.
   {
      HypreParMatrix *KFull = coupling.k.ParallelAssemble();
      KtFullMat = KFull->Transpose();
      delete KFull;
   }


   // Integrator for (v, v').
   fluids.fu.AddDomainIntegrator(new VectorMassIntegrator(*fMassCoeff));
   // Integrators for A_AL(v, v') = 1/Re (grad v, grad v') + alpha (div v, div v').
   // ElasticityIntegrator(lambda, mu) with mu = 0 gives lambda (div v, div v').
   //fluids.fu.AddDomainIntegrator(new VectorDiffusionIntegrator(*fReciprocalReCoeff));
   for (const auto &make : integrators.Fu) { fluids.fu.AddDomainIntegrator(make()); }
   //if (alpha != 0.0) { fluids.fu.AddDomainIntegrator(new ElasticityIntegrator(*alphaCoeff, *zeroCoeff)); }
   // Integrator for the skew-symmetric convection form
   //    O(u*; v, v') = 1/2 (u*.grad v, v') - 1/2 (u*.grad v', v).
   // ConservativeVectorConvectionIntegrator(q, a) represents -a (v, q.grad v'),
   // so a = +0.5 gives the required -1/2 (u*.grad v', v).
   fluids.fu.AddDomainIntegrator(new VectorConvectionIntegrator(*ustar_coef, 0.5));
   fluids.fu.AddDomainIntegrator(new ConservativeVectorConvectionIntegrator(*ustar_coef, 0.5));
   
   // Outflow convection term, only turn on if there is an outlet.
   outlet_marker = bcs_.outlet;
   spaces[3]->GetEssentialTrueDofs(bcs_.outlet, ess_tdof_p_outlet);
   if (outlet_marker.Sum() > 0)
   {
      ustar_x_coeff = new GridFunctionCoefficient(ustar_gf, 1);
      outflowCoeff = new TransformedCoefficient(ustar_x_coeff, [](real_t ux) { return 0.5 * std::max(ux, 0.0); });
      fluids.fu.AddBoundaryIntegrator(new VectorMassIntegrator(*outflowCoeff), outlet_marker);
   }

   //smallPressureCoeff = new ConstantCoefficient(1e-12);
   //fluids.smallPressure.AddDomainIntegrator(new MassIntegrator(*smallPressureCoeff));
   for (const auto &make : integrators.smallPressure) { fluids.smallPressure.AddDomainIntegrator(make()); }
   fluids.smallPressure.Assemble(); 
   fluids.smallPressure.Finalize();

   rhs_mu = new ParBilinearForm(spaces[2]);
   rhs_mu->AddDomainIntegrator(new VectorMassIntegrator(*fMassCoeff));
   rhs_mu->Assemble();
   rhs_mu->Finalize();


   //*****************************************************************************************************//
   //**************************************** Preconditioner *********************************************//
   //*****************************************************************************************************//

   /// Define integrators for preconditioner.
   // Current density preconditioner.
   djCoeff = new ConstantCoefficient(1.0);
   liprec.dj.AddDomainIntegrator(new VectorFEMassIntegrator(*djCoeff));  
   liprec.dj.AddDomainIntegrator(new DivDivIntegrator(*djCoeff));  
   liprec.dj.Assemble();
   liprec.dj.Finalize();

   // Electric potential preconditioner.
   mphiCoeff = new ConstantCoefficient(1.0);
   liprec.mphi.AddDomainIntegrator(new MassIntegrator(*mphiCoeff));
   liprec.mphi.Assemble();
   liprec.mphi.Finalize();

   // Pressure preconditioner (part 1).
   mpCoeff = new ConstantCoefficient(1.0);
   liprec.mp.AddDomainIntegrator(new MassIntegrator(*mpCoeff));
   liprec.mp.Assemble();
   liprec.mp.Finalize();

   // Pressure preconditioner (part 2).
   spCoeff = new ConstantCoefficient(1.0);
   liprec.sp.AddDomainIntegrator(new DiffusionIntegrator(*spCoeff));
   liprec.sp.Assemble();
   liprec.sp.Finalize();

   // Bilinear form for velocity preconditioner.
   // Integrator for (v, v').
   liprec.fk.AddDomainIntegrator(new VectorMassIntegrator(*fMassCoeff));
   // Integrators for A_AL(v, v').
   liprec.fk.AddDomainIntegrator(new VectorDiffusionIntegrator(*fReciprocalReCoeff));
   //if (alpha != 0.0) { liprec.fk.AddDomainIntegrator(new ElasticityIntegrator(*alphaCoeff, *zeroCoeff)); }
   // Integrator for O(u_n; v, v').
   liprec.fk.AddDomainIntegrator(new VectorConvectionIntegrator(*ustar_coef, 0.5));
   liprec.fk.AddDomainIntegrator(new ConservativeVectorConvectionIntegrator(*ustar_coef, 0.5));
   liprec.fk.AddDomainIntegrator(new VectorMassIntegrator(*fkBxVBxVcoeff));

   if (bcs_.outlet.Sum() > 0) { liprec.fk.AddBoundaryIntegrator(new VectorMassIntegrator(*outflowCoeff), outlet_marker); }

   P = new LiPreconditioner(spaces, block_trueOffsets, params.time.dt, params.time.theta, 
                     params.physics.alpha1(), params.solver.use_ads_for_current_density, logger);
   P->SetVerbose(params.solver.debug > 0);

   // Discrete divergence of the current density (exact when the potential
   // space is L2 of the same order as the RT space).
   div_j = std::make_unique<ParDiscreteLinearOperator>(spaces[0], spaces[1]);
   div_j->AddDomainInterpolator(new DivergenceInterpolator);
   div_j->Assemble();
   div_j->Finalize();

   //*****************************************************************************************************//
   //**************************************** Preconditioner *********************************************//
   //*****************************************************************************************************//

   // Read flags for whether to remove means from pressure and potential.
   remove_pressure_mean  = bcs_.remove_pressure_mean;
   remove_potential_mean = bcs_.remove_potential_mean;

}

int LmmhdOperator::OperatorSize(const Array<ParFiniteElementSpace *> fes)
{
   int op_size = 0;
   for(int i = 0; i < fes.Size(); i++)
   {
      op_size += fes[i]->GetTrueVSize();
   }

   return op_size;
};

void LmmhdOperator::UpdateUStar(int step)
{
   // u* approximates u at t^{n+1/2}: u^0 on the first step, then the
   // second-order extrapolation (3 u^n - u^{n-1}) / 2.
   if (step == 0)
   {
      *ustar_gf = u_gf_n_1;
   }
   else
   {
      *ustar_gf = u_gf_n_1;
      *ustar_gf *= (1.0 + params.time.theta);
      ustar_gf->Add(-params.time.theta, u_gf_n_2);
   }

   *ustar_coef = ustar_gf;
}

void LmmhdOperator::UpdateIntegrators()
{
   fluids.fu.Update();
   fluids.fu.Assemble();
   fluids.fu.Finalize();

   liprec.fk.Update();
   liprec.fk.Assemble();
   liprec.fk.Finalize();
}

void LmmhdOperator::RemoveMeans()
{
   // Remove mean from pressure and potential.  Only do this if nullspace
   // needs removing from the problem (i.e. all Neumann BCs).
   if (remove_potential_mean)  { potential_mean_remover.RemoveMean(X->GetBlock(1)); }
   if (remove_pressure_mean)  { pressure_mean_remover.RemoveMean(X->GetBlock(3)); }
}

void LmmhdOperator::SetGridFunctionsFromTrueDofs()
{
   j_gf.SetFromTrueDofs(X->GetBlock(0));
   phi_gf.SetFromTrueDofs(X->GetBlock(1));
   ubar_gf.SetFromTrueDofs(X->GetBlock(2));
   p_gf.SetFromTrueDofs(X->GetBlock(3));
}

void LmmhdOperator::ReconstructPhysicalVelocityFromUBar(int step)
{
   if (step == 0)
   {
      u_gf = ubar_gf; 
      return; 
   }

   u_gf = ubar_gf;
   u_gf.Add(-(1.0 - params.time.theta), u_gf_n_1);
   u_gf *= 1.0 / params.time.theta;
}

real_t LmmhdOperator::CalcNorms()
{
      // Calculate relative L2-norm of grid functions between this and previous time-step.
      real_t cd_rel_l2 = rel_L2_norm(j_gf, j_gf_n_1, spaces[0]);
      if (Mpi::Root()) {std::cout << "Relative L2 Norm for current density: " << cd_rel_l2 << std::endl;}
      logger << "Relative L2 Norm for current density: " << cd_rel_l2 << std::endl;

      real_t elp_rel_l2 = rel_L2_norm(phi_gf, phi_gf_n_1, spaces[1]);
      if (Mpi::Root()) {std::cout << "Relative L2 Norm for electric potential: " << elp_rel_l2 << std::endl;}
      logger << "Relative L2 Norm for electric potential: " << elp_rel_l2 << std::endl;

      real_t vel_rel_l2 = rel_L2_norm(u_gf, u_gf_n_1, spaces[2]);
      if (Mpi::Root()) {std::cout << "Relative L2 Norm for velocity: " << vel_rel_l2 << std::endl;}
      logger << "Relative L2 Norm for velocity: " << vel_rel_l2 << std::endl;

      real_t pres_rel_l2 = rel_L2_norm(p_gf, p_gf_n_1, spaces[3]);
      if (Mpi::Root()) {std::cout << "Relative L2 Norm for pressure: " << pres_rel_l2 << std::endl;}
      logger << "Relative L2 Norm for pressure: " << pres_rel_l2 << std::endl;

      // Charge conservation: ||div J_h||_L2 relative to ||J_h||_L2.  With
      // matching RT_k x L2_k spaces this should be at the level of the linear
      // solver tolerance.
      ParGridFunction divj_gf(spaces[1]);
      div_j->Mult(j_gf, divj_gf);
      ConstantCoefficient zero_s(0.0);
      const real_t divj_l2 = divj_gf.ComputeL2Error(zero_s);
      if (Mpi::Root()) {std::cout << "Charge conservation check: ||div J||_L2 = " << divj_l2 << std::endl;}

      // Divergence check for velocity.
      Vector ut, Bu(spaces[3]->GetTrueVSize());
      u_gf.GetTrueDofs(ut);            // u^n including the Dirichlet values
      BFullMat->Mult(ut, Bu);
      const real_t Bu_norm = ParNormlp(Bu, 2.0, spaces[0]->GetComm());
      if (Mpi::Root()) { std::cout << "Weak divergence check: ||B u^n|| = " << Bu_norm << std::endl; }


      return std::max({cd_rel_l2, elp_rel_l2, vel_rel_l2, pres_rel_l2});
}

void LmmhdOperator::UpdateHistory()
{
   u_gf_n_2 = u_gf_n_1;
   u_gf_n_1 = u_gf;

   j_gf_n_1 = j_gf;
   phi_gf_n_1 = phi_gf;
   p_gf_n_1 = p_gf;
}

void LmmhdOperator::SetBCs()
{
   // Project BCs onto grid functions.
   j_gf.ProjectBdrCoefficientNormal(*currentD_DBC, *ess_bdr_marker[0]);
   phi_gf.ProjectBdrCoefficient(*electPot_DBC, *ess_bdr_marker[1]);
   u_gf.ProjectBdrCoefficient(*velocity_DBC, *ess_bdr_marker[2]);
   ubar_gf.ProjectBdrCoefficient(*velocity_bar_DBC, *ess_bdr_marker[2]);
   p_gf.ProjectBdrCoefficient(*pressure_DBC, *ess_bdr_marker[3]);
}

void LmmhdOperator::FormASystem()
{
   // Zero RHS before setting values.
   *RHS = 0.0;

   Vector Rp, Rphi, Ru, X_dummy;
   Vector aux_x, aux_rhs;

   // The mixed forms are only used to remove contribution from Dirichlet BC 
   // to the RHS. They are, therefore given a zero test-space vector.
   Vector zero_phi(spaces[1]->GetVSize()); zero_phi = 0.0;
   Vector zero_u(spaces[2]->GetVSize()); zero_u = 0.0;
   Vector zero_p(spaces[3]->GetVSize()); zero_p = 0.0;

   magnetics.mj.FormLinearSystem(ess_tdof_j,
                                 j_gf,
                                 rj,
                                 magnetics.MjMat_h,
                                 X->GetBlock(0),
                                 RHS->GetBlock(0),
                                 true);

   magnetics.g.FormRectangularLinearSystem(ess_tdof_j,
                                             ess_tdof_phi,
                                             j_gf,
                                             zero_phi,
                                             magnetics.GMat_h,
                                             X_dummy,
                                             Rphi);
   RHS->GetBlock(1) += Rphi;

   fluids.fu.FormLinearSystem(ess_tdof_u,
                              ubar_gf,
                              ru,
                              fluids.FuMat_h,
                              X->GetBlock(2),
                              RHS->GetBlock(2),
                              true);

   coupling.k.FormRectangularLinearSystem(ess_tdof_j,
                                          ess_tdof_u,
                                          j_gf,
                                          zero_u,
                                          coupling.KMat_h,
                                          X_dummy,
                                          Ru);

   // Block (2,0) is -kappa K: Ru = -K j_bc.
   RHS->GetBlock(2).Add(-params.physics.kappa, Ru);

   fluids.smallPressure.FormLinearSystem(ess_tdof_p,
                                          p_gf,
                                          rp,
                                          fluids.smallPressureMat_h,
                                          X->GetBlock(3),
                                          RHS->GetBlock(3),
                                          true);

   // Block (3,2) is B: Rp = -B ubar_bc.
   fluids.b.FormRectangularLinearSystem(ess_tdof_u,
                                          ess_tdof_p,
                                          ubar_gf,
                                          zero_p,
                                          fluids.BMat_h,
                                          X_dummy,
                                          Rp);
   RHS->GetBlock(3) += Rp;

   // Block (0,2) is K^T: remove contribution from the velocity Dirichlet data
   // using the un-eliminated K^T, then restore the essential current rows.
   {
      Vector u_bc(spaces[2]->GetTrueVSize());
      u_bc = 0.0;
      const Vector &Xu = X->GetBlock(2);
      for (int i = 0; i < ess_tdof_u.Size(); i++)
      {
         u_bc(ess_tdof_u[i]) = Xu(ess_tdof_u[i]);
      }
      Vector Kt_bc(spaces[0]->GetTrueVSize());
      KtFullMat->Mult(u_bc, Kt_bc);
      Vector &Rj = RHS->GetBlock(0);
      Rj -= Kt_bc;
      const Vector &Xj = X->GetBlock(0);
      for (int i = 0; i < ess_tdof_j.Size(); i++)
      {
         Rj(ess_tdof_j[i]) = Xj(ess_tdof_j[i]);
      }
   }
}

void LmmhdOperator::FormPSystem()
{
  liprec.dj.FormSystemMatrix(ess_tdof_j, liprec.DjMat_h);
  liprec.mphi.FormSystemMatrix(ess_tdof_phi, liprec.MphiMat_h);
  liprec.mp.FormSystemMatrix(ess_tdof_p, liprec.MpMat_h);
  liprec.sp.FormSystemMatrix(ess_tdof_p_outlet, liprec.SpMat_h);
  liprec.fk.FormSystemMatrix(ess_tdof_u, liprec.FkMat_h);
}

void LmmhdOperator::SetupConstantBlocks()
{
   // Everything except Fu / Fk is independent of time and of u*, so the
   // matrices, their transposes and the corresponding preconditioner pieces
   // (including the MUMPS factorisation / AMG hierarchies) are built once.
   // The matrices returned through the OperatorHandles are owned by the
   // forms and are not re-created by later FormLinearSystem calls.
   MjMat = magnetics.MjMat_h.As<HypreParMatrix>();
   GMat  = magnetics.GMat_h.As<HypreParMatrix>();
   KMat  = coupling.KMat_h.As<HypreParMatrix>();
   BMat  = fluids.BMat_h.As<HypreParMatrix>();
   HypreParMatrix *smallPressureMat = fluids.smallPressureMat_h.As<HypreParMatrix>();

   GtMat = GMat->Transpose();
   BtMat = BMat->Transpose();
   KtMat = KMat->Transpose();

   // Momentum-row coupling block -kappa K (the J and phi rows are left
   // unscaled; LiPreconditioner is consistent with this scaling, see its
   // header comment).
   KMatScaled = new HypreParMatrix(*KMat);
   (*KMatScaled) *= -params.physics.kappa;

   // Mass matrix for the (2/tau) (u^n, v') term on the right-hand side.
   MuMat = rhs_mu->ParallelAssemble();

   A->SetBlock(0,0, MjMat);
   A->SetBlock(0,1, GtMat);
   A->SetBlock(1,0, GMat);
   A->SetBlock(0,2, KtMat);
   A->SetBlock(2,0, KMatScaled);
   A->SetBlock(2,3, BtMat);
   A->SetBlock(3,2, BMat);
   A->SetBlock(3,3, smallPressureMat);

   FormPSystem();
   P->SetPressurePreconditioner(liprec.MpMat_h.As<HypreParMatrix>(),
                                liprec.SpMat_h.As<HypreParMatrix>(),
                                remove_pressure_mean);
   P->SetElectricPotentialPreconditioner(liprec.MphiMat_h.As<HypreParMatrix>());
   P->SetCurrentDensityPreconditioner(liprec.DjMat_h.As<HypreParMatrix>(),
                                      GtMat, KtMat);

   constant_blocks_assembled = true;
}

void LmmhdOperator::Step(real_t &time)
{
   SetBCs();

   FormASystem(); // FormLinearSystem and FormRectangularLinearSystem calls for entries of A matrix.

   if (!constant_blocks_assembled) { SetupConstantBlocks(); }

   // Fu changes every step (u* in the convection term), so its matrix is
   // re-created by the form and must be re-registered with the operator.
   FuMat = fluids.FuMat_h.As<HypreParMatrix>();
   A->SetBlock(2,2, FuMat);

   // (2/tau) (u^n, v') term on the right-hand side of the velocity equation.
   // Essential rows keep the Dirichlet values set by FormLinearSystem.
   {
      Vector u_old(spaces[2]->GetTrueVSize());
      u_gf_n_1.GetTrueDofs(u_old);
      Vector Mu_u_old(spaces[2]->GetTrueVSize());
      MuMat->Mult(u_old, Mu_u_old);
      Mu_u_old.SetSubVector(ess_tdof_u, 0.0);
      RHS->GetBlock(2) += Mu_u_old;
   }

   lmmhd_solver->SetOperator(*A);

   // Velocity preconditioner (depends on u*).
   liprec.fk.FormSystemMatrix(ess_tdof_u, liprec.FkMat_h);
   FkMat = liprec.FkMat_h.As<HypreParMatrix>();
   P->SetVelocityPreconditioner(FkMat, BtMat);

   lmmhd_solver->SetPreconditioner(*P);

   lmmhd_solver->Mult(*RHS, *X);

   // Report the true residual of the block system.
   Vector residual(*RHS);
   A->Mult(*X, residual);
   residual.Neg();
   residual += *RHS;
   //const real_t global_norm = ParNormlp(residual, 2.0, spaces[0]->GetComm());
   //if (Mpi::Root()) std::cout << "global_norm = " << global_norm << std::endl;
   logger << "FGMRES iterations: " << lmmhd_solver->GetNumIterations() << std::endl;
}

LmmhdOperator::~LmmhdOperator()
{
   delete lmmhd_solver;
   delete fgmres_monitor;
   delete A;
   delete X;
   delete Xn_1;
   delete RHS;
   delete P;

   delete currentD_DBC;
   delete electPot_DBC;
   delete pressure_DBC;
   delete velocity_n_1_Coeff;
   delete velocity_bar_DBC;

   delete zeroCoeff;
   delete oneCoeff;
   delete vectorZeroCoeff;

   delete B;
   delete fkBxVBxVcoeff;
   delete fMassCoeff;
   delete fReciprocalReCoeff;
   delete alphaCoeff;

   delete ustar_gf;

   delete bCoeff;
   delete mjCoeff;
   //delete gCoeff;
   delete kCoeffVec;
   delete kCoeff;
   //delete smallPressureCoeff;

   delete djCoeff;
   delete mphiCoeff;
   delete mpCoeff;
   delete spCoeff;

   delete rhs_mu;

   // Matrices owned by this class (the others are owned by the forms'
   // OperatorHandles).
   delete GtMat;
   delete BtMat;
   delete KtMat;
   delete KtFullMat;
   delete KMatScaled;
   delete MuMat;
   delete BFullMat;

   delete outflowCoeff;
   delete ustar_x_coeff;
}
