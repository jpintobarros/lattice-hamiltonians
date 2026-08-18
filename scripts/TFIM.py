from numpy import zeros, e, pi
from scipy.linalg import eigh

def construct_basis(L):
    N = 2**L
    basis_dict = {}
    basis_dict['state list']=[]
    count=0
    for i in range(0,N,2):
        s = format(i, 'b').zfill(L)
        basis_dict[count] = s
        basis_dict[s] = count
        count+=1
        basis_dict['state list'].append(s)
    return basis_dict

def construct_hamiltonian(L, J, h):
    basis_dict = construct_basis(L)
    N=len(basis_dict['state list'])
    H = zeros((N,N))
    for i,s in enumerate(basis_dict['state list']):
        # Diagonal term: -h * sum(sigma_z)
        H[i, i] -= h * sum(1 if bit == '1' else -1 for bit in s)

        # Off-diagonal term: -J * sum(sigma_x * sigma_x)
        for j in range(L-1):
            # Flip the j-th spin
            flipped_s = list(s)
            flipped_s[j] = '0' if s[j] == '1' else '1'
            flipped_s = ''.join(flipped_s)
            flipped_index = basis_dict[flipped_s]
            H[i, flipped_index] -= J
    return H

