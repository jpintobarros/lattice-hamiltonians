from numpy import zeros, e, pi
from scipy.linalg import eigh

def construct_basis(L,fixed_value='0'):
    N = 2**L
    basis_dict = {}
    basis_dict['state list']=[]
    count=0
    for i in range(int(fixed_value),N,2):
        s = format(i, 'b').zfill(L)
        basis_dict[count] = s
        basis_dict[s] = count
        count+=1
        basis_dict['state list'].append(s)
    return basis_dict

def construct_hamiltonian(L, J, h,basis_dict):
    N=len(basis_dict['state list'])
    H = zeros((N,N))
    for i,s in enumerate(basis_dict['state list']):
        # Diagonal term: -J * sum_{<ij>} sigma_z(i) sigma_z(j)
        zz_sum = 0
        for j in range(L):
            zz_sum += (1 if s[j] == s[(j+1)%L] else -1)
        H[i, i] -= J * zz_sum

        # Off-diagonal term: -h * sum_i sigma_x(i)
        for j in range(L-1):
            flipped_s = list(s)
            flipped_s[j] = '0' if s[j] == '1' else '1'
            flipped_s = ''.join(flipped_s)
            flipped_index = basis_dict[flipped_s]
            H[i, flipped_index] -= h
    return H

