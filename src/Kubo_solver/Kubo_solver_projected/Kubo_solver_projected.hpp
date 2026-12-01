#ifndef KUBO_SOLVER_PROJECTED_HPP
#define KUBO_SOLVER_PROJECTED_HPP

#include <vector>

#include "../Kubo_solver_filtered/Kubo_solver_filtered.hpp"
#include "../../Device/Graphene_KaneMele.hpp"


/*
  Filtered Kubo solver that keeps only the k-window block  P T_n(H) P  of the Chebyshev polynomials.

  P projects onto the k-points kept by Graphene_KaneMele (within k_range of the Dirac points).
  Unlike the device's k_space mode, which iterates the truncated Hamiltonian P H P, the recursion
  here uses the full real-space Hamiltonian H, disorder included:

      |r_P>      = P |r>                      random vector drawn on the real-space lattice, projected
      |phi_n>    = T_n(H) |r_P>               full real-space recursion (scattering out of the window and back is kept)
      stored_n   = P |phi_n>                  only the window block is filtered and stored

  The velocity operators are k-diagonal, so they are applied inside the window. Memory for the
  filtered buffers therefore scales with the window size, while the recursion vectors span the lattice.
  The stored buffers have the same layout as in Kubo_solver_filtered, so its Greenwood/Bastin/Sea FFT
  routines and post-processing are reused unchanged.

  Only works with Graphene_KaneMele, the device with the real-space <-> k-space FFT implemented.
*/
class Kubo_solver_projected : public Kubo_solver_filtered{
private:
  Graphene_KaneMele& km_;

  // Random vector drawn in real space on the whole lattice and projected onto the k-window.
  void generate_window_vec( std::vector<type>& rand_k, int r );

  void projected_polynomial_cycle( type** poly_buffer_re, type** poly_buffer_im, type* rand_k, int s, int vel_op );

  // Projects a real-space vector onto the k-window, applies the second velocity for kets,
  // and accumulates section s of the result into the filtered buffers.
  void store_moment( int m, const type* real_vec, std::vector<type>& k_vec, std::vector<type>& k_vel, std::vector<type>& tmp,
		     type** poly_buffer_re, type** poly_buffer_im, int s, int vel_op );

public:
  Kubo_solver_projected( solver_vars&, Device&, KB_filter& );

  // The buffers hold window vectors, not lattice vectors.
  int stored_dim() override { return km_.window_dim(); };

  void compute();
};

#endif //KUBO_SOLVER_PROJECTED_HPP
