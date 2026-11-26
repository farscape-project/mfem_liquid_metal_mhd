#pragma once

// Sample a vector field on the two centrelines of the cross-section x = x0 of
// a box [0,Lx] x [0,Ly] x [0,Lz] and write a CSV with ParaView-style columns
// (Points_0..2, <name>_0..2), so tests/regression/duct_analytic.py can read it
// like a ParaView slice export.
//
// Collective: call on every rank.  Only rank 0 writes the file.

#include "mfem.hpp"

#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>

inline void WriteCentrelineCSV(mfem::ParGridFunction &field, mfem::real_t x0,
                               mfem::real_t Ly, mfem::real_t Lz, int n,
                               const std::string &file,
                               const std::string &name = "velocity")
{
   mfem::ParMesh &pmesh = *field.ParFESpace()->GetParMesh();
   const int vdim = field.VectorDim();
   const int np = 2 * n;

   // Points 0..n-1: along y at z = Lz/2.  Points n..2n-1: along z at y = Ly/2.
   mfem::DenseMatrix pts(3, np);
   for (int i = 0; i < n; i++)
   {
      const mfem::real_t s = mfem::real_t(i) / (n - 1);
      pts(0, i) = x0;     pts(1, i) = s * Ly;       pts(2, i) = 0.5 * Lz;
      pts(0, n + i) = x0; pts(1, n + i) = 0.5 * Ly; pts(2, n + i) = s * Lz;
   }

   // In parallel each point is assigned to exactly one rank; elsewhere the
   // element id is -1.
   mfem::Array<int> elems;
   mfem::Array<mfem::IntegrationPoint> ips;
   pmesh.FindPoints(pts, elems, ips, false);

   mfem::Vector local(vdim * np + np), global(vdim * np + np);
   local = 0.0;
   mfem::Vector val(vdim);
   for (int p = 0; p < np; p++)
   {
      if (elems[p] < 0) { continue; }
      field.GetVectorValue(elems[p], ips[p], val);
      for (int c = 0; c < vdim; c++) { local(vdim * p + c) = val(c); }
      local(vdim * np + p) = 1.0;   // found-count
   }
   MPI_Reduce(local.GetData(), global.GetData(), local.Size(),
              mfem::MPITypeMap<mfem::real_t>::mpi_type, MPI_SUM, 0, pmesh.GetComm());

   if (!mfem::Mpi::Root()) { return; }

   std::ofstream out(file);
   out << std::setprecision(17)
       << "Points_0,Points_1,Points_2";
   for (int c = 0; c < vdim; c++) { out << "," << name << "_" << c; }
   out << "\n";
   int missing = 0;
   for (int p = 0; p < np; p++)
   {
      if (global(vdim * np + p) < 0.5) { missing++; continue; }
      out << pts(0, p) << "," << pts(1, p) << "," << pts(2, p);
      for (int c = 0; c < vdim; c++) { out << "," << global(vdim * p + c); }
      out << "\n";
   }
   if (missing > 0)
   {
      std::cerr << "WriteCentrelineCSV: " << missing << " of " << np
                << " points not found in the mesh (outside the domain?)" << std::endl;
   }
}