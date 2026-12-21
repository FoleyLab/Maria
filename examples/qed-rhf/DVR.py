import psi4
import numpy as np

# create constants
amu2au = 1 / psi4.constants.au2amu
ang2bohr = 1 / psi4.constants.bohr2angstroms

def create_mass_matrix(mol):
    """
    Creates a mass matrix for the molecule `mol`.
    """
    M = np.array([])

    for i in range(mol.natom()):
        M = np.concatenate((M, np.ones(3) * mol.mass(i) * amu2au))

    M = np.diag(M)
    return M

def get_l(wfn, mode_index, mode_type='q'):
    """
    Returns the ro-vib mode displacement vector of the mode `mode_index`
    """
    return wfn.frequency_analysis[mode_type].data.T[mode_index]

def x_to_q(x_mode, M):
    """
    Turns a cartesian displacement vector into a mass weighted displacement vector.
    """
    q = np.sqrt(M) @ x_mode
    if q.ndim == 1:
        q /= np.linalg.norm(q)
    else:
        q /= np.linalg.norm(q, axis=0)

    return q

def build_Q(M, l, natom):
    """
    Build geometry displacement matrix Q
    """
    Q = (np.linalg.inv(np.sqrt(M)) @ l).reshape(natom, 3)
    return Q

def geometry_update(mol, Q, scalar):
    """
    Creates a new molecule object with an updated geometry
    """
    # get new atom locations
    Q_eq = mol.geometry().to_array()
    Q_new = Q_eq + Q * scalar
    Q_psi4 = psi4.core.Matrix.from_array(Q_new)

    # build new molecule and update geometry
    new_mol = mol.clone()
    new_mol.set_geometry(Q_psi4)
    new_mol.update_geometry()

    return new_mol

def T_eq(i, j, delta):
    """
    Return the T_ij element coffactor of the kinetic energy matrix according to Colbert and Miller (1992) eq. 2.1 
    """
    return (-1) **(i - j) / (2 * delta **2)

def DVR_evaluate(e_grid, h, return_in='wavenumbers'):
    """
    Evaluate the DVR anharmonic frequency from a grid of energies
    """
    # build kinetic (T) and potential (V) energy matrices
    T = np.zeros((e_grid.shape[0], e_grid.shape[0]))
    V = np.zeros((e_grid.shape[0], e_grid.shape[0]))

    for i in range(e_grid.shape[0]):
        for j in range(e_grid.shape[0]):
            if i == j:
                V[i,j] = e_grid[i]
                T[i,j] = np.pi **2 / 3 * T_eq(i, j, h)

            else:
                T[i,j] = 2 * (-1) **(i-j) / (i - j) **2 * T_eq(i, j, h)

    H = T + V
    eig = np.linalg.eigh(H)[0]
    if return_in == 'wavenumbers' or return_in=='wavenumber' or return_in=='cm^-1':
        return (eig[1] - eig[0]) * psi4.constants.hartree2wavenumbers
    else:
        return (eig[1] - eig[0])

def build_energy_grid(mol, method, Q, N, h):
    """
    Build an energy grid for DVR evaluation
    """
    grid = np.arange(N) - N // 2
    grid = grid * h
    e_grid = np.zeros(N)

    i = 0
    for g in grid:
        new_mol = geometry_update(mol, Q, g)
        e = psi4.energy(method, molecule=new_mol)

        e_grid[i] = e
        i += 1

    return e_grid

def run_DVR(mol, method, Q, N, h, return_in='wavenumbers'):
    """
    Creates an energy grid and evaluates DVR anharmonic frequencyon energy grid
    """
    e_grid = build_energy_grid(mol, method, Q, N, h)
    freq = DVR_evaluate(e_grid, h, return_in=return_in)

    return freq

def run_DVR_scan(mol, method, Q, N_arr, h_steps, return_in='wavenumbers'):
    """
    Creates a scan of DVR anharmonic frequencies
    """
    freq_arr = np.zeros((h_steps.shape[0], N_arr.shape[0]))

    for i in range(h_steps.shape[0]):
        h = h_steps[i]
        for j in range(N_arr.shape[0]):
            n = N_arr[j]

            freq_arr[i,j] = run_DVR(mol, method, Q, n, h, return_in=return_in)

    return freq_arr
