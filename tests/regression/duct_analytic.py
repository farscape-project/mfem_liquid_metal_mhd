#!/usr/bin/env python3
"""
Compare lmmhd_solver duct-flow results with the Hunt-II / Shercliff analytic solution.

The script reads ParaView-style CSV file(s) of a cross-sectional slice (x = const) of the
MFEM solution and compares the streamwise velocity along the two centrelines with the
analytic solution of the HuntII class (Hunt 1965; Ni et al. 2007, Appendix A).

Command line:
    duct_analytic.py <input_file> <Ha> <Re> <dB>
"""

import sys
from types import SimpleNamespace
import os

import numpy as np
import pandas as pd

USAGE = ("Usage: {prog} <input_file> <Ha> <Re> <dB>\n"
         "  Ha : Hartmann number as defined in the solver (sqrt(kappa*Re), mesh-unit length)\n"
         "  dB : Hartmann-wall conduction ratio, 0 = insulating (Shercliff), inf = perfectly conducting (Hunt)\n"
         "  e.g. {prog} slice_yz.csv 20 10 0")

# =====================================================================================
# USER SETTINGS (defaults; the regression tests pass their own values)
# =====================================================================================

LABELS    = None            # e.g. ["20^2", "30^2", "40^2"]; None uses the file names

# Case parameters (as in params.in)
LY    = 2.0                 # duct size in y
LZ    = 2.0                 # duct size in z
FIELD = "z"                 # direction of the applied field: "y" or "z"
U_AVG = 1.0                 # bulk velocity of the simulation

# Numerics / output
VELOCITY_COLUMN = "velocity_0"   # CSV column with the streamwise velocity ("velocity:0" in older ParaView)
NUM_K_POINTS    = 100            # Fourier terms in the analytic series
TOL             = 1e-6           # tolerance when picking centreline points

# Legend text. Optional placeholders: {label} = entry of LABELS (or file name),
# {err} = relative L2 error of that MFEM line. Use plain text if you want neither.
LEGEND_MFEM_SIDE         = "MFEM, along y"
LEGEND_MFEM_HARTMANN     = "MFEM, along z"
LEGEND_ANALYTIC_SIDE     = "Analytic, along y"
LEGEND_ANALYTIC_HARTMANN = "Analytic, along z"

# Plot colours: one per centreline direction
COLOUR_SIDE     = [0.7, 0.2, 0.2]   # line between side walls
COLOUR_HARTMANN = [0.2, 0.2, 0.7]   # line between Hartmann walls

# =====================================================================================

# =====================================================================================
# HuntII analytic solution - Rupert Eardley-Brunt.
# =====================================================================================

class HuntII:
    """Class for computing the Hunt-II analytic solution.

    This class computes analytic solutions to the Hunt-II case, originally derived in
    Hunt J C R 1965 J. Fluid Mech. 21 577-90, using the formulation detailed in
    Appendix A of Ni M J, Munipalli R, Huang P, Morley N B and Abdou M A 2007
    J. Comput. Phys. 227 205-28.

    In addition to being applicable to the Hunt-II case, in the limit of dB=0
    this solution generalises to the Shercliff solution for perfectly insulating
    Hartmann and side walls, originally derived in Shercliff J A 1953
    Math. Proc. Camb. Phil. Soc. 49 136-44

    The magnetic field is applied in the y direction, with Hartmann walls of length 2b
    and side walls of length 2a such that -b<x<b, -a<y<a. Flow is in the positive z
    direction, and the analytic solution gives the velocity and induced magnetic field
    z-components, with x and y components of both equal to zero, as well as the
    pressure drop in the z direction.
    """

    def __init__(
        self,
        Ha,
        a,
        b,
        dB,
        num_k_points,
        x,
        y,
        dyn_visc,
        conductivity,
        permeability,
    ):
        """Constructs the necessary attributes for the HuntII object.

        Parameters
        ----------
        Ha : int or float
            Hartmann Number.
        a : int or float
            Side wall half-height (y-axis).
        b : int or float
            Hartmann wall half-width (x-axis).
        dB : int, float or np.inf
            Hartmann wall conduction ratio, (t_w*sigma_w)/(a*sigma),
            where t_w is wall thickness, sigma_w is wall conductivity,
            and sigma is fluid conductivity.
        num_k_points : int
            Number of Fourier iterations.
        x : float or 1D numpy.ndarray
            x-axis points (-b<=x<=b, order ascending).
        y : float or 1D numpy.ndarray
            y-axis points (-a<=y<=a, order ascending).
        dyn_visc : float
            Dynamic viscosity.
        conductivity : float
            Fluid conductivity.
        permeability : float
            Fluid permeability.


        Returns
        -------
        None.

        """

        self.Ha = Ha
        self.a = a
        self.b = b
        self.dB = dB
        self.num_k_points = num_k_points
        if isinstance(x, (float, np.floating)) and isinstance(x, (float, np.floating)):
            self.x = [x]
            self.y = [y]
            self.single_point = True
        elif type(x) is not np.ndarray or type(y) is not np.ndarray:
            raise Exception(
                "Either both x and y must be numpy arrays, or both must be floats"
            )
        else:
            self.x = x
            self.y = y
            self.single_point = False
        self.dyn_visc = dyn_visc
        self.conductivity = conductivity
        self.permeability = permeability

        self.l_ratio = self.b / self.a
        self.xXi = [x_val / self.a for x_val in self.x]
        self.yEta = [y_val / self.a for y_val in self.y]
        self.xyShape = (len(self.x), len(self.y))

        self._scaling_constraint = None
        self._solved = False

    def analytic_solve(self):
        """Calculate the nondimensional velocity, magnetic field,
        flow rate and average velocity."""
        k_list = list(range(0, self.num_k_points))
        v = np.zeros(self.xyShape)
        h = np.zeros(self.xyShape)
        Q = 0

        for k in k_list:
            # calculate term in V equation
            # calculate term in H equation
            # add terms to V and H equations

            # calculate common terms
            alpha_k = self._alphak(k)
            N_k = self._Nk(alpha_k)
            r1_k = self._rk(k, 1, alpha_k)
            r2_k = self._rk(k, 2, alpha_k)

            vXi_k = np.zeros(self.xyShape[0])
            vEta_k = np.zeros(self.xyShape[1])

            hXi_k = np.zeros(self.xyShape[0])
            hEta_k = np.zeros(self.xyShape[1])

            # compute xXi constant part
            vXi_constant = self._vXiConstant(k, alpha_k)

            # compute xXi variable part
            for n in range(len(self.xXi)):
                xi_val = self.xXi[n]
                vXi_k[n] = self._vXiComponent(vXi_constant, alpha_k, xi_val)
            hXi_k = vXi_k

            # compute yEta constant parts
            term2_k_constant = self._term2kConstant(r1_k, r2_k, N_k)
            term3_k_constant = self._term3kConstant(r1_k, r2_k, N_k)

            # compute yEta variable parts
            for n in range(len(self.yEta)):
                eta_val = self.yEta[n]

                v2 = self._v2k(r1_k, eta_val, term2_k_constant)
                v3 = self._v3k(r2_k, eta_val, term3_k_constant)
                vEta_k[n] = self._vEtak(v2, v3)

                h2 = self._h2k(r1_k, eta_val, term2_k_constant)
                h3 = self._h3k(r2_k, eta_val, term3_k_constant)
                hEta_k[n] = self._hEtak(h2, h3)

            # compute outer product of orthogonal components
            v_k = np.outer(vXi_k, vEta_k)
            h_k = np.outer(hXi_k, hEta_k)

            v += v_k
            h += h_k

            # calculate Q_k
            vXi_integral = self._vXiIntegral(alpha_k)
            v2_k_integral = self._v2kIntegral(r1_k)
            v3_k_integral = self._v3kIntegral(r2_k)
            Q_Xi_component = vXi_constant * vXi_integral
            Q_v2 = term2_k_constant * v2_k_integral
            Q_v3 = term3_k_constant * v3_k_integral
            Q_Eta_component = self._QEtak(Q_v2, Q_v3)
            Q_k = Q_Xi_component * Q_Eta_component

            Q += Q_k

        v = np.transpose(v)
        h = np.transpose(h)

        if self.single_point:
            v = float(v)
            h = float(h)

        self.v = v
        self.h = h
        self.Q = Q
        self.average_velocity = self.Q / (4 * self.l_ratio)
        self._solved = True

    def _alphak(self, k):
        alpha_k = (k + 0.5) * np.pi / self.l_ratio
        return alpha_k

    def _Nk(self, alpha_k):
        N_k = np.sqrt(self.Ha**2 + 4 * alpha_k**2)
        return N_k

    def _rk(self, k, pm, alpha_k):

        if pm == 1:
            m = 1
        elif pm == 2:
            m = -1
        else:
            raise ValueError("pm must be 1 or 2")

        r_k = 0.5 * (m * self.Ha + np.sqrt(self.Ha**2 + 4 * alpha_k**2))
        return r_k

    def _vXiConstant(self, k, alpha_k):
        vXi_constant = 2 * ((-1) ** k) / (self.l_ratio * alpha_k**3)
        return vXi_constant

    def _vXiComponent(self, vXi_constant, alpha_k, xi_val):
        vXi_variable = np.cos(alpha_k * xi_val)
        vXi_component = vXi_constant * vXi_variable
        return vXi_component

    def _vEtak(self, v2, v3):
        vEta_component_k = 1 - v2 - v3
        return vEta_component_k

    def _hEtak(self, h2, h3):
        hEta_component_k = h2 - h3
        return hEta_component_k

    def _term2kConstant(self, r1_k, r2_k, N_k):
        dB = self.dB
        if dB == np.inf:
            term2_k_constant = r2_k / (N_k * (1 + np.exp(-2 * r1_k)))
            return term2_k_constant
        else:
            num = (dB * r2_k + ((1 - np.exp(-2 * r2_k)) / (1 + np.exp(-2 * r2_k)))) / 2
            den = (((1 + np.exp(-2 * r1_k)) / 2) * dB * N_k) + (
                (1 + np.exp(-2 * (r1_k + r2_k))) / (1 + np.exp(-2 * r2_k))
            )
            term2_k_constant = num / den
            return term2_k_constant

    def _v2k(self, r1_k, eta_val, term2_k_constant):
        v2_k_variable = np.exp(-r1_k * (1 - eta_val)) + np.exp(-r1_k * (1 + eta_val))
        v2_k = term2_k_constant * v2_k_variable
        return v2_k

    def _h2k(self, r1_k, eta_val, term2_k_constant):
        h2_k_variable = np.exp(-r1_k * (1 - eta_val)) - np.exp(-r1_k * (1 + eta_val))
        h2_k = term2_k_constant * h2_k_variable
        return h2_k

    def _term3kConstant(self, r1_k, r2_k, N_k):
        dB = self.dB
        if dB == np.inf:
            term3_k_constant = r1_k / (N_k * (1 + np.exp(-2 * r2_k)))
            return term3_k_constant
        else:
            num = (dB * r1_k + ((1 - np.exp(-2 * r1_k)) / (1 + np.exp(-2 * r1_k)))) / 2
            den = (((1 + np.exp(-2 * r2_k)) / 2) * dB * N_k) + (
                (1 + np.exp(-2 * (r1_k + r2_k))) / (1 + np.exp(-2 * r1_k))
            )
            term3_k_constant = num / den
            return term3_k_constant

    def _v3k(self, r2_k, eta_val, term3_k_constant):
        v3_k_variable = np.exp(-r2_k * (1 - eta_val)) + np.exp(-r2_k * (1 + eta_val))
        v3_k = term3_k_constant * v3_k_variable
        return v3_k

    def _h3k(self, r2_k, eta_val, term3_k_constant):
        h3_k_variable = np.exp(-r2_k * (1 - eta_val)) - np.exp(-r2_k * (1 + eta_val))
        h3_k = term3_k_constant * h3_k_variable
        return h3_k

    def _vXiIntegral(self, alpha_k):
        v_Xi_integral = (2 / alpha_k) * np.sin(alpha_k * self.l_ratio)
        return v_Xi_integral

    def _v2kIntegral(self, r1_k):
        v2_k_integral = (2 / r1_k) * (1 - np.exp(-2 * r1_k))
        return v2_k_integral

    def _v3kIntegral(self, r2_k):
        v3_k_integral = (2 / r2_k) * (1 - np.exp(-2 * r2_k))
        return v3_k_integral

    def _QEtak(self, Q_v2, Q_v3):
        Q_Eta_component_k = 2 - Q_v2 - Q_v3
        return Q_Eta_component_k

    def set_scaled_pressure_drop(self, scaled_pressure_drop):
        """Set a dimensional pressure drop to constrain scaling of analytic solution.

        Parameters
        ----------
        scaled_pressure_drop : float
            Dimensional pressure drop (-dp/dz), e.g. in simulation units.

        Raises
        ------
        Exception
            If analytic_solve has not been run
        Exception
            If scaled_average_velocity has been set
        """
        if not self._solved:
            raise Exception(
                "Must run analytic_solve before scaled results can be obtained."
            )
        if self._scaling_constraint:
            raise Exception(
                "Cannot set scaled_pressure_drop if "
                "scaled_average_velocity is already set"
            )
        self._scaling_constraint = "Set Pressure Drop"
        self.scaled_pressure_drop = scaled_pressure_drop
        self.scaled_average_velocity = (
            self.average_velocity * scaled_pressure_drop * (self.a**2 / self.dyn_visc)
        )

    def set_scaled_average_velocity(self, scaled_average_velocity):
        """Set a dimensional average velocity to constrain scaling of analytic solution.

        Parameters
        ----------
        scaled_average_velocity : float
            Dimensional average velocity, e.g. in simulation units.

        Raises
        ------
        Exception
            If analytic_solve has not been run
        Exception
            If scaled_pressure_drop has been set
        """
        if not self._solved:
            raise Exception(
                "Must run analytic_solve before scaled results can be obtained."
            )

        if self._scaling_constraint:
            raise Exception(
                "Cannot set scaled_average_velocity if "
                "scaled_pressure_drop is already set"
            )
        self._scaling_constraint = "Set Average Velocity"
        self.scaled_average_velocity = scaled_average_velocity
        self.scaled_pressure_drop = (
            self.scaled_average_velocity / self.average_velocity
        ) * (self.dyn_visc / self.a**2)

    def calculate_scaled_solution(self):
        """Calculate scaled solution a previously set scaling constraint.

        Raises
        ------
        Exception
            If analytic_solve has not been run
        Exception
            If scaling constraint not set
        """
        if not self._solved:
            raise Exception(
                "Must run analytic_solve before scaled results can be obtained."
            )
        if not self._scaling_constraint:
            raise Exception(
                "Cannot calculate scaled fields until either "
                "set_scaled_average_velocity "
                "or set_scaled_pressure_drop has been called."
            )
        self._calculate_scaled_velocity()
        self._calculate_scaled_H_field()
        self._calculate_scaled_B_field()

    def _calculate_scaled_velocity(self):
        self.scaled_velocity_z = (
            self.v * self.scaled_pressure_drop * (self.a**2) / self.dyn_visc
        )

    def _calculate_scaled_H_field(self):
        self.scaled_H_field_z = (
            self.h
            * self.scaled_pressure_drop
            * self.a**2
            * np.sqrt(self.conductivity / self.dyn_visc)
        )

    def _calculate_scaled_B_field(self):
        self.scaled_B_field_z = self.scaled_H_field_z * self.permeability


# =====================================================================================
# End of HuntII class.
# =====================================================================================


AXIS = {"x": 0, "y": 1, "z": 2}


def parse_command_line(argv):
    """Return (csv_path, Ha, Re, dB) from the command line, or exit with usage."""
    usage = USAGE.format(prog=argv[0])
    if len(argv) != 5:
        print(usage, file=sys.stderr)
        print(f"Error: expected 4 arguments, got {len(argv) - 1}", file=sys.stderr)
        sys.exit(1)
    try:
        # float("inf") gives infinity, so "inf" works directly
        return argv[1], float(argv[2]), float(argv[3]), float(argv[4])
    except ValueError:
        print(usage, file=sys.stderr)
        print("Error: Ha, Re and dB must be numbers (dB may be 'inf')", file=sys.stderr)
        sys.exit(1)


def settings(csv_files, Ha, Re, dB, Ly=LY, Lz=LZ, field=FIELD, u_avg=U_AVG,
             labels=LABELS, velocity_col=VELOCITY_COLUMN, nk=NUM_K_POINTS, tol=TOL, out=None):
    """Collect and check the settings."""
    if labels is not None and len(labels) != len(csv_files):
        sys.exit("LABELS needs one entry per file in CSV_FILES")
    if field not in ("y", "z"):
        sys.exit('FIELD must be "y" or "z"')
    return SimpleNamespace(csv=list(csv_files), labels=labels, Re=float(Re), Ha=float(Ha),
                           Ly=float(Ly), Lz=float(Lz), field=field, dB=dB, u_avg=float(u_avg),
                           velocity=velocity_col, nk=int(nk), tol=float(tol), out=out)


def read_slice(path, velocity_col):
    """Read a ParaView CSV and return a DataFrame with columns y, z, u.

    Accepts both column styles: "Points_1" (recent ParaView) and "Points:1" (older).
    """
    df = pd.read_csv(path)

    def column(*names):
        for n in names:
            if n in df.columns:
                return df[n]
        sys.exit(f"{path}: none of the columns {names} found. Available: {list(df.columns)}")

    alt_velocity = velocity_col.replace("_", ":") if "_" in velocity_col else velocity_col.replace(":", "_")
    return pd.DataFrame({"y": column("Points_1", "Points:1"),
                         "z": column("Points_2", "Points:2"),
                         "u": column(velocity_col, alt_velocity)})


def extract_line(df, along, across, centre, tol):
    """Points on the line across = centre (closest available), averaged over duplicates."""
    d = np.abs(df[across] - centre)
    line = df[d <= d.min() + tol]
    used = line[across].mean()
    # ParaView writes shared nodes once per element: average duplicates.
    line = line.groupby(line[along].round(10))["u"].mean()
    return line.index.values, line.values, used


class Analytic:
    """Wraps HuntII with the solver's geometry, orientation and scaling."""

    def __init__(self, args):
        self.args = args
        self.yc, self.zc = 0.5 * args.Ly, 0.5 * args.Lz
        # HuntII: B along its y (half-length a), Hartmann walls normal to B, side walls at x = +-b.
        if args.field == "z":
            self.a, self.b = 0.5 * args.Lz, 0.5 * args.Ly
        else:
            self.a, self.b = 0.5 * args.Ly, 0.5 * args.Lz
        self.Ha_full = args.Ha
        self.Ha = self.Ha_full * self.a          # half-width (along B) Hartmann number
        self.mu = 1.0 / args.Re                  # rho = 1, U = L = 1 in solver units

    def _hunt(self, x_cls, y_cls):
        h = HuntII(Ha=self.Ha, a=self.a, b=self.b, dB=self.args.dB, num_k_points=self.args.nk,
                   x=np.asarray(x_cls, float), y=np.asarray(y_cls, float),
                   dyn_visc=self.mu, conductivity=1.0, permeability=1.0)
        h.analytic_solve()
        h.set_scaled_average_velocity(self.args.u_avg)
        h.calculate_scaled_solution()
        return h

    def on_line(self, along, coords):
        """Analytic u on the centreline running along solver axis `along` ('y' or 'z')."""
        s = np.asarray(coords, float) - (self.yc if along == "y" else self.zc)
        # Which HuntII axis does the solver axis map to?
        cls_axis = "y" if along == self.args.field else "x"
        lim = self.a if cls_axis == "y" else self.b
        s = np.clip(s, -lim, lim)
        if cls_axis == "x":
            h = self._hunt(s, [0.0])
            return h.scaled_velocity_z[0, :], h
        h = self._hunt([0.0], s)
        return h.scaled_velocity_z[:, 0], h


def line_errors(args, ana, path):
    """Relative L2 error of the MFEM velocity along each centreline of one CSV file.

    Returns {"y": err_along_y, "z": err_along_z} and the extracted lines.
    """
    df = read_slice(path, args.velocity)
    errors, lines = {}, {}
    for along, across, centre in (("y", "z", ana.zc), ("z", "y", ana.yc)):
        c, u, used = extract_line(df, along, across, centre, args.tol)
        u_ana = ana.on_line(along, c)[0]
        errors[along] = float(np.linalg.norm(u - u_ana) / np.linalg.norm(u_ana))
        lines[along] = (c, u)
    return errors, lines


def centreline_errors(csv_path, Ha, Re, dB, Ly=LY, Lz=LZ, field=FIELD, u_avg=U_AVG,
                      velocity_col=VELOCITY_COLUMN, nk=NUM_K_POINTS, tol=TOL):
    """Relative L2 errors {"y": ..., "z": ...} of one CSV against the analytic solution."""
    args = settings([csv_path], Ha, Re, dB, Ly=Ly, Lz=Lz, field=field, u_avg=u_avg,
                    velocity_col=velocity_col, nk=nk, tol=tol)
    errors, _ = line_errors(args, Analytic(args), csv_path)
    return errors


def plot_centrelines(csv_files, Ha, Re, dB, out, Ly=LY, Lz=LZ, field=FIELD, u_avg=U_AVG,
                     labels=LABELS, title_extra=""):
    """Plot MFEM centreline velocities from csv_files against the analytic solution.

    Saves the figure to `out` and returns {csv_path: {"y": err, "z": err}}.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Move legend location depending on Hunt or Shercliff
    legend_location = "upper center" if np.isinf(dB) else "lower center"

    args = settings(csv_files, Ha, Re, dB, Ly=Ly, Lz=Lz, field=field, u_avg=u_avg,
                    labels=labels, out=out)
    ana = Analytic(args)
    labels = args.labels or args.csv

    # Dense analytic curves for plotting.
    curves = {}
    for along, L in (("y", args.Ly), ("z", args.Lz)):
        c = np.linspace(0.0, L, 401)
        curves[along] = (c, ana.on_line(along, c)[0])

    fig, ax = plt.subplots(figsize=(7, 5))
    colour = {args.field: COLOUR_HARTMANN, ("y" if args.field == "z" else "z"): COLOUR_SIDE}
    markers = ["o", "s", "^", "D", "v"]
    handles = {"y": [], "z": []}      # legend entries per direction (one legend column each)
    all_errors = {}

    for k, (csv_path, lab) in enumerate(zip(args.csv, labels)):
        errors, lines = line_errors(args, ana, csv_path)
        all_errors[csv_path] = errors
        for along in ("y", "z"):
            c, u = lines[along]
            template = LEGEND_MFEM_HARTMANN if along == args.field else LEGEND_MFEM_SIDE
            h, = ax.plot(c, u, linestyle="none", marker=markers[k % len(markers)], ms=3,
                         color=colour[along],
                         label=template.format(label=lab, err=f"{errors[along]:.1e}"))
            handles[along].append(h)

    for along in ("y", "z"):
        c, u = curves[along]
        h, = ax.plot(c, u, "-", lw=1.4, color=colour[along], alpha=0.9,
                     label=LEGEND_ANALYTIC_HARTMANN if along == args.field else LEGEND_ANALYTIC_SIDE)
        handles[along].append(h)

    ax.set_xlabel("position across the duct, y or z")
    ax.set_ylabel(r"streamwise velocity $u_x$")
    ax.set_ylim(bottom=0)
    ax.set_xlim(0, max(args.Ly, args.Lz))
    ax.grid(True, ls="--", alpha=0.5)
    # Two columns: side-wall direction (red) on the left, Hartmann direction (blue) on the right.
    side = "y" if args.field == "z" else "z"
    left, right = handles[side], handles[args.field]
    ax.legend(handles=left + right, ncol=2, fontsize=8, loc=legend_location)

    case_name = "Shercliff" if args.dB == 0 else "Hunt"
    fig.suptitle(f"Centreline velocity: {case_name}, Ha = {ana.Ha_full:g}, Re = {args.Re:g}"
                 + (f"\n{title_extra}" if title_extra else ""))
    fig.tight_layout()
    fig.savefig(out, dpi=150 if title_extra else 300, bbox_inches="tight")
    plt.close(fig)
    return all_errors


def main():
    path, Ha, Re, dB = parse_command_line(sys.argv)

    case = "shercliff" if dB == 0 else ("hunt" if np.isinf(dB) else f"dB{dB:g}")
    out = os.path.join(os.path.dirname(os.path.abspath(path)),
                       f"centreline_{case}_Ha{Ha:g}_Re{Re:g}.png")

    for csv_path, errors in plot_centrelines([path], Ha, Re, dB, out).items():
        print(f"{csv_path}: relative L2 error along y = {errors['y']:.3e}, "
              f"along z = {errors['z']:.3e}")
    print(f"\nFigure written to {out}\n")


if __name__ == "__main__":
    main()