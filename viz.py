import numpy as np
import ufl
import basix.ufl
from dolfinx import fem, mesh
from dolfinx.fem.petsc import assemble_matrix, assemble_vector, apply_lifting, set_bc
from mpi4py import MPI
from petsc4py import PETSc
import matplotlib.pyplot as plt

# 1. Mesh Creation (Channel)
# To keep it simple, we use a rectangle. For a real bulge, import a .msh file.
domain = mesh.create_rectangle(MPI.COMM_WORLD, [[0.0, 0.0], [5.0, 1.0]], [100, 20])

# 2. Function Spaces (Taylor-Hood P2-P1)
v_el = basix.ufl.element("Lagrange", domain.topology.cell_name(), 2, shape=(domain.geometry.dim,))
p_el = basix.ufl.element("Lagrange", domain.topology.cell_name(), 1)
V = fem.functionspace(domain, v_el)
Q = fem.functionspace(domain, p_el)

# 3. Parameters
rho = fem.Constant(domain, PETSc.ScalarType(1.05))
mu = fem.Constant(domain, PETSc.ScalarType(0.035))
dt = 0.01
T = 0.5

# 4. Boundary Conditions
# Inflow (Left)
u_inlet = fem.Function(V)
u_inlet.interpolate(lambda x: np.stack((4 * 1.5 * x[1] * (1.0 - x[1]), np.zeros_like(x[1]))))
in_facets = mesh.locate_entities_boundary(domain, 1, lambda x: np.isclose(x[0], 0))
bc_in = fem.dirichletbc(u_inlet, fem.locate_dofs_topological(V, 1, in_facets))

# Outflow (Right)
out_facets = mesh.locate_entities_boundary(domain, 1, lambda x: np.isclose(x[0], 5.0))
bc_out = fem.dirichletbc(PETSc.ScalarType(0), fem.locate_dofs_topological(Q, 1, out_facets), Q)

# Walls (No-slip)
wall_facets = mesh.locate_entities_boundary(domain, 1, lambda x: np.logical_or(np.isclose(x[1], 0), np.isclose(x[1], 1)))
u_noslip = np.array([0.0, 0.0], dtype=PETSc.ScalarType)
bc_wall = fem.dirichletbc(u_noslip, fem.locate_dofs_topological(V, 1, wall_facets), V)

bcu = [bc_in, bc_wall]
bcp = [bc_out]

# 5. Variational Forms (IPCS)
u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
p, q = ufl.TrialFunction(Q), ufl.TestFunction(Q)
u_n, u_s, u_corr = fem.Function(V), fem.Function(V), fem.Function(V)
p_n, p_corr = fem.Function(Q), fem.Function(Q)

# Step 1: Tentative Velocity
F1 = (rho / dt) * ufl.dot(u - u_n, v) * ufl.dx \
     + rho * ufl.dot(ufl.dot(u_n, ufl.grad(u_n)), v) * ufl.dx \
     + ufl.inner(2 * mu * ufl.sym(ufl.grad(u)), ufl.grad(v)) * ufl.dx \
     - ufl.dot(p_n, ufl.div(v)) * ufl.dx
a1 = fem.form(ufl.lhs(F1)); L1 = fem.form(ufl.rhs(F1))

# Step 2: Pressure Correction
a2 = fem.form(ufl.dot(ufl.grad(p), ufl.grad(q)) * ufl.dx)
L2 = fem.form(ufl.dot(ufl.grad(p_n), ufl.grad(q)) * ufl.dx - (rho / dt) * ufl.div(u_s) * q * ufl.dx)

# Step 3: Velocity Correction
a3 = fem.form(ufl.dot(u, v) * ufl.dx)
L3 = fem.form(ufl.dot(u_s, v) * ufl.dx - (dt / rho) * ufl.dot(ufl.grad(p_corr - p_n), v) * ufl.dx)

# 6. Matrix Assembly & Solvers
A1 = assemble_matrix(a1, bcs=bcu); A1.assemble()
A2 = assemble_matrix(a2, bcs=bcp); A2.assemble()
A3 = assemble_matrix(a3); A3.assemble()

solver1 = PETSc.KSP().create(domain.comm); solver1.setOperators(A1); solver1.setType("bcgs")
solver2 = PETSc.KSP().create(domain.comm); solver2.setOperators(A2); solver2.setType("cg")
solver3 = PETSc.KSP().create(domain.comm); solver3.setOperators(A3); solver3.setType("cg")

# 7. Time Loop
t = 0
print("Solving...")
while t < T:
    t += dt

    # Step 1: Tentative velocity
    b1 = assemble_vector(L1)
    apply_lifting(b1, [a1], [bcu])
    set_bc(b1, bcu)
    solver1.solve(b1, u_s.x.petsc_vec)
    u_s.x.scatter_forward()

    # Step 2: Pressure correction
    b2 = assemble_vector(L2)
    apply_lifting(b2, [a2], [bcp])
    set_bc(b2, bcp)
    solver2.solve(b2, p_corr.x.petsc_vec)
    p_corr.x.scatter_forward()

    # Step 3: Velocity correction
    b3 = assemble_vector(L3)
    solver3.solve(b3, u_corr.x.petsc_vec)
    u_corr.x.scatter_forward()

    u_n.x.array[:] = u_corr.x.array[:]
    p_n.x.array[:] = p_corr.x.array[:]

    if np.isclose(t % 0.1, 0):
        print(f"t={t:.2f}s | Max V: {np.max(np.abs(u_n.x.array)):.2f}")

# 8. Final Plot
P1_v = fem.functionspace(domain, ("Lagrange", 1, (domain.geometry.dim,)))
u_v = fem.Function(P1_v)
u_v.interpolate(u_n)
coords = domain.geometry.x[:, :2]
u_mag = np.linalg.norm(u_v.x.array.reshape(-1, domain.geometry.dim), axis=1)

plt.figure(figsize=(10, 3))
plt.tricontourf(coords[:, 0], coords[:, 1], u_mag, levels=40, cmap="jet")
plt.colorbar(label="Velocity")
plt.title("Aneurysm Simulation Result")
plt.savefig("aneurysm_plot.png")
print("Done. Saved 'aneurysm_plot.png'")
