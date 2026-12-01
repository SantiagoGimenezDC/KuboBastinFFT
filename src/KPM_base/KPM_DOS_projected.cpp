#include <iostream>
#include <stdexcept>
#include <vector>

#include "KPM_DOS_projected.hpp"



static Graphene_KaneMele& as_KaneMele( Device& device ){
  Graphene_KaneMele* km = dynamic_cast<Graphene_KaneMele*>( &device );
  if( !km )
    throw std::invalid_argument( "KPM_DOS_projected only works with the Graphene_KaneMele device" );
  if( km->isKspace() )
    throw std::invalid_argument( "KPM_DOS_projected runs the recursion in real space; set k_space = false" );
  return *km;
}


KPM_DOS_projected::KPM_DOS_projected( solver_vars& parameters, Device& device ) :
  KPM_DOS_solver( parameters, device ), km_( as_KaneMele( device ) ) {

  std::cout<<"Projected DOS: k-window of "<<km_.window_dim()<<" states out of "<<km_.lattice_dim()<<" ("
	   <<100.0 * double( km_.window_dim() ) / double( km_.lattice_dim() )<<"%)"<<std::endl;
}



// rand_vec() holds the random vector on the real-space lattice; replace it by P r (still in real
// space) and run the usual moment recursion, which then gives < P r | T_n(H) | P r >.
void KPM_DOS_projected::compute_rand_vec( int r ){

  std::vector<type> k_r( km_.window_dim() );

  km_.to_kSpace_pruned( k_r.data(), rand_vec() );
  km_.to_rSpace_pruned( rand_vec(), k_r.data() );

  KPM_DOS_solver::compute_rand_vec( r );
}
