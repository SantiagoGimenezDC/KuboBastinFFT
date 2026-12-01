#ifndef KPM_DOS_PROJECTED_HPP
#define KPM_DOS_PROJECTED_HPP

#include "KPM_base.hpp"
#include "../Device/Graphene_KaneMele.hpp"


/*
  DOS from the k-window block of the Chebyshev expansion:

      mu_n = < r | P T_n(H) P | r >  =  < P r | T_n(H) | P r >

  P projects onto the k-points kept by Graphene_KaneMele (within k_range of the Dirac points), and
  the recursion uses the full real-space Hamiltonian H, disorder included. Since P is a projector,
  projecting the starting vector is enough: the inner product with P r applies the second P.

  Compare with KPM_DOS_solver on the same device in k-space mode (k_space = true), which expands
  T_n(P H P): with the same seed both start from the same P r, so the runs differ only in
  P T_n(H) P versus T_n(P H P). They agree for a clean lattice, where H is k-diagonal.

  Only works with Graphene_KaneMele in real-space mode (k_space = false).
*/
class KPM_DOS_projected : public KPM_DOS_solver{
private:
  Graphene_KaneMele& km_;

public:
  KPM_DOS_projected( solver_vars&, Device& );

  virtual void compute_rand_vec( int ) override;
};

#endif //KPM_DOS_PROJECTED_HPP
