import numpy as np
import ufl
from dolfinx import fem, mesh, plot
from dolfinx.fem.petsc import assemble_matrix, assemble_vector, apply_lifting, set_bc
from mpi4py import MPI
from petsc4py import PETSc
import basix.ufl

# 1. Create Mesh (Rectangle Channel)
# For a real aneurysm, import a .msh file from Gmsh or VMTK


domain = mesh.create_rectangle(MPI.COMM_WORLD, [[0.0, 0.0], [5.0, 1.0]], [100, 20])

v_el = basix.ufl.element("Lagrange", domain.topology.cell_name(), 2, shape=(domain.geometry.dim,))
p_el = basix.ufl.element("Lagrange", domain.topology.cell_name(), 1)


# 2. Use lowercase 'functionspace' (this is a common change in modern dolfinx)
V = fem.functionspace(domain, v_el)
Q = fem.functionspace(domain, p_el)


# 2. Physical Parameters
rho = fem.Constant(domain, 1.05)  # Density
mu = fem.Constant(domain, 0.035)   # Dynamic viscosity
dt = 0.01

# 3. Boundary Conditions
# Inflow: Constant or pulsatile velocity on left (x=0)
u_inlet = fem.Function(V)
u_inlet.interpolate(lambda x: np.stack((4 * 1.5 * x[1] * (1.0 - x[1]), np.zeros_like(x[1]))))
inlet_facets = mesh.locate_entities_boundary(domain, domain.topology.dim-1, lambda x: np.isclose(x[0], 0))

# For the Inlet (Function-based): 
# Remove the 'Q' at the end. It knows it belongs to V.
bc_in = fem.dirichletbc(u_inlet, fem.locate_dofs_topological(V, domain.topology.dim-1, inlet_facets))




# Outflow: Zero pressure on right (x=5)
outlet_facets = mesh.locate_entities_boundary(domain, domain.topology.dim-1, lambda x: np.isclose(x[0], 5))


bc_out = fem.dirichletbc(PETSc.ScalarType(0), 
                         fem.locate_dofs_topological(Q, domain.topology.dim-1, outlet_facets), 
                         Q)



# 4. Variational Formulations (IPCS)
u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
p, q = ufl.TrialFunction(Q), ufl.TestFunction(Q)
u_n, u_s = fem.Function(V), fem.Function(V) # previous and tentative velocity
p_n, p_  = fem.Function(Q), fem.Function(Q) # previous and new pressure

# Tentative velocity step
F1 = rho/dt * ufl.dot(u - u_n, v) * ufl.dx + \
     rho * ufl.dot(ufl.dot(u_n, ufl.grad(u_n)), v) * ufl.dx + \
     ufl.inner(2*mu*ufl.sym(ufl.grad(u)), ufl.grad(v)) * ufl.dx - \
     ufl.dot(p_n, ufl.div(v)) * ufl.dx
a1 = fem.form(ufl.lhs(F1))
L1 = fem.form(ufl.rhs(F1))

# Pressure correction step
a2 = fem.form(ufl.dot(ufl.grad(p), ufl.grad(q)) * ufl.dx)
L2 = fem.form(ufl.dot(ufl.grad(p_n), ufl.grad(q)) * ufl.dx - (rho/dt)*ufl.div(u_s)*q * ufl.dx)

# Velocity correction step
a3 = fem.form(ufl.dot(u, v) * ufl.dx)
L3 = fem.form(ufl.dot(u_s, v) * ufl.dx - (dt/rho)*ufl.dot(ufl.grad(p_ - p_n), v) * ufl.dx)

# 5. Solver Setup & Time Loop
# Setup PETSc solvers (KSP) for each step here...
# Loop through time and use solve(a, L) patterns.

