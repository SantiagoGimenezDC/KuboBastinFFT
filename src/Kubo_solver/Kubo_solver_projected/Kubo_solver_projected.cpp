#include <algorithm>
#include <iostream>
#include <stdexcept>

#include "Kubo_solver_projected.hpp"



static Graphene_KaneMele& as_KaneMele( Device& device ){
  Graphene_KaneMele* km = dynamic_cast<Graphene_KaneMele*>( &device );
  if( !km )
    throw std::invalid_argument( "Kubo_solver_projected only works with the Graphene_KaneMele device" );
  if( km->isKspace() )
    throw std::invalid_argument( "Kubo_solver_projected runs the recursion in real space; set k_space = false" );
  return *km;
}


Kubo_solver_projected::Kubo_solver_projected( solver_vars& parameters, Device& device ) :
  Kubo_solver_FFT( parameters, device ), km_( as_KaneMele( device ) ) {

  std::cout<<"Projected solver: k-window of "<<km_.window_dim()<<" states out of "<<km_.lattice_dim()<<" ("
	   <<100.0 * double( km_.window_dim() ) / double( km_.lattice_dim() )<<"%)"<<std::endl;
}



// Same structure as Kubo_solver_FFT::polynomial_cycle:
//   bras (vel = false):  stores  P T_m(H) P r
//   kets (vel = true):   stores  v2 P T_m(H) P v1 r      (v1, v2 act inside the window)
// rand_vec_ is the random vector on the real-space lattice.
void Kubo_solver_projected::polynomial_cycle( storageType polys, Chebyshev_states& cheb_vectors, int s, bool vel ){

  const int    M      = parameters_.M_;
  const size_t window = km_.window_dim();

  std::vector<type> k_r( window ), k_vec( window ), k_vel( window ),
                    start( std::max<size_t>( km_.lattice_dim(), km_.parameters().DIM_ ) );


  // Starting vector P r (or v1 P r), built in the window and sent to real space.
  km_.to_kSpace_pruned( k_r.data(), rand_vec_ );
  if( vel )
    km_.k_vel_op( k_vec.data(), k_r.data(), parameters_.vel_dir_1_ );
  else
    k_vec = k_r;
  km_.to_rSpace_pruned( start.data(), k_vec.data() );

  cheb_vectors.reset( start.data() );


//=================================KPM Step 0======================================//
  store_moment( polys[0], cheb_vectors(0), vel, s, k_vec, k_vel );

//=================================KPM Step 1======================================//
  cheb_vectors.update();
  store_moment( polys[1], cheb_vectors(1), vel, s, k_vec, k_vel );

//=================================KPM Steps 2 and on===============================//
  for( int m = 2; m < M; m++ ){
    cheb_vectors.update();
    store_moment( polys[m], cheb_vectors(2), vel, s, k_vec, k_vel );

    if ( ( m + 1 ) % 50 == 0 || m == M-1 )
      std::cout << "\r        Computed: " << m+1 << "/" << M <<" moments."<< std::flush;
  }
}



void Kubo_solver_projected::store_moment( type* dest, const type* real_vec, bool vel, int s,
					  std::vector<type>& k_vec, std::vector<type>& k_vel ){

  const int window    = stored_dim(),
            num_parts = parameters_.num_parts_,
            sec_size  = window / num_parts,
            length    = sec_size + ( s == num_parts - 1 ? window % num_parts : 0 );

  km_.to_kSpace_pruned( k_vec.data(), real_vec );        // P |phi_m>

  const type* src = k_vec.data();
  if( vel ){
    km_.k_vel_op( k_vel.data(), k_vec.data(), parameters_.vel_dir_2_ );
    src = k_vel.data();
  }

#pragma omp parallel for
  for( int i = 0; i < length; i++ )
    dest[i] = src[ s * sec_size + i ];
}
