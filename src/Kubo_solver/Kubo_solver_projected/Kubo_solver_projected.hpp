#ifndef KUBO_SOLVER_PROJECTED_HPP
#define KUBO_SOLVER_PROJECTED_HPP

#include <vector>

#include "../Kubo_solver_FFT/Kubo_solver_FFT.hpp"
#include "../../Device/Graphene_KaneMele.hpp"


/*
  Kubo solver (regular FFT version, as solver type "normal") that keeps only the k-window block
  P T_n(H) P of the Chebyshev polynomials.

  P projects onto the k-points kept by Graphene_KaneMele (within k_range of the Dirac points).
  Unlike the device's k_space mode, which iterates the truncated Hamiltonian P H P, the recursion
  here uses the full real-space Hamiltonian H, disorder included:

      |r>        random vector drawn on the real-space lattice (same as a "normal" run)
      |phi_n>  = T_n(H) P |r>          full real-space recursion: scattering out of the window and back is kept
      stored_n = P |phi_n>             only the window block is stored

  The velocity operators are k-diagonal, so they are applied inside the window. The Chebyshev
  buffers (M vectors each for bras and kets) therefore scale with the window, while the three
  recursion vectors span the lattice. The stored buffers have the layout Kubo_solver_FFT expects,
  so its Greenwood/Bastin/Sea FFT routines and post-processing are used unchanged.

  Only works with Graphene_KaneMele in real-space mode (k_space = false).
*/
class Kubo_solver_projected : public Kubo_solver_FFT{
private:
  Graphene_KaneMele& km_;

  // Projects a real-space vector onto the k-window, applies the second velocity for kets,
  // and copies section s into dest.
  void store_moment( type* dest, const type* real_vec, bool vel, int s,
		     std::vector<type>& k_vec, std::vector<type>& k_vel );

public:
  Kubo_solver_projected( solver_vars&, Device& );

  int stored_dim() override { return int( km_.window_dim() ); };

  void polynomial_cycle( storageType, Chebyshev_states&, int, bool ) override;
};

#endif //KUBO_SOLVER_PROJECTED_HPP
