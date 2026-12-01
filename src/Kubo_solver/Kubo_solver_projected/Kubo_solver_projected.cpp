#include <algorithm>
#include <iostream>
#include <stdexcept>
#include <string>
#include <omp.h>

#include "Kubo_solver_projected.hpp"
#include "../time_station_2.hpp"



static Graphene_KaneMele& as_KaneMele( Device& device ){
  Graphene_KaneMele* km = dynamic_cast<Graphene_KaneMele*>( &device );
  if( !km )
    throw std::invalid_argument( "Kubo_solver_projected only works with the Graphene_KaneMele device" );
  return *km;
}


Kubo_solver_projected::Kubo_solver_projected( solver_vars& parameters, Device& device, KB_filter& filter ) :
  Kubo_solver_filtered( parameters, device, filter ), km_( as_KaneMele( device ) ) {}



void Kubo_solver_projected::compute(){

  time_station_2 solver_station;
  solver_station.start();


  //----------------Initializing the Device and filter---------------//
  if( parameters_.a_ == -1.0 )
    throw std::invalid_argument( "Kubo_solver_projected needs the spectral bounds a and b in the input (automatic detection is not supported)" );

  if( parameters_.b_ != 0.0 )
    std::cout<<"WARNING: b = "<<parameters_.b_<<" != 0. Graphene_KaneMele applies the shift b inconsistently "
	     <<"(Hr_ket vs Hr_update_cheb); results are only reliable for b = 0."<<std::endl;

  filter_.compute_filter();
  filter_.compute_k_dis( parameters_.a_, parameters_.b_ );
  device_.adimensionalize( parameters_.a_, parameters_.b_ );
  //-----------------------------------------------------------------//



  //--------------------Catch all necessary parameters--------------------//
  const size_t FULL_DIM = km_.lattice_dim();             // real-space recursion vectors
  const int    SUBDIM   = int(km_.window_dim());      // k-window: stored, filtered vectors

  int num_parts = parameters_.num_parts_,
      SEC_SIZE  = SUBDIM / num_parts + SUBDIM % num_parts;
  parameters_.SECTION_SIZE_ = SEC_SIZE;

  int R = parameters_.R_,
      D = parameters_.dis_real_;

  std::string run_dir  = parameters_.run_dir_,
              filename = parameters_.filename_;

  int M_dec = filter_.M_dec();

  parameters_.num_p_ = filter_.parameters().nump_;
  int nump = parameters_.num_p_;
  //-------------Finished Catching all necessary parameters----------------//



  //---------------------------Memory estimates-----------------------//
  r_type buffer_mem    = r_type( 4.0 * r_type(M_dec) * r_type(SEC_SIZE) * sizeof(type) ) / 1E9,
         recursion_mem = r_type( ( 3.0 * r_type(FULL_DIM) + 3.0 * r_type(SUBDIM) ) * sizeof(type) ) / 1E9,
         FFT_mem       = r_type( ( 1 + omp_get_max_threads() * ( 8 + 1 ) ) * r_type(nump) * sizeof(type) ) / 1E9;

  std::cout<<std::endl;
  std::cout<<"Projected solver: k-window of "<<SUBDIM<<" states out of "<<FULL_DIM<<" ("
	   <<100.0 * r_type(SUBDIM) / r_type(FULL_DIM)<<"%)"<<std::endl;
  std::cout<<"Expected memory cost breakdown:"<<std::endl;
  std::cout<<"   Chebyshev buffers (k-window):  "<< buffer_mem    <<" GBs"<<std::endl;
  std::cout<<"   Recursion vectors (lattice):   "<< recursion_mem <<" GBs"<<std::endl;
  std::cout<<"   FFT auxiliary lines:           "<< FFT_mem       <<" GBs"<<std::endl<<std::endl;
  std::cout<<"TOTAL:  "<< buffer_mem + recursion_mem + FFT_mem <<" GBs"<<std::endl<<std::endl;
  //--------------------Finished Memory estimates--------------------//



  /*------------Memory allocation--------------*/
  // Each buffer holds M_dec filtered vectors of SEC_SIZE entries; the solver routines take type**.
  auto make_buffer = [&]( std::vector<std::vector<type>>& storage, std::vector<type*>& ptrs ){
    storage.assign( M_dec, std::vector<type>( SEC_SIZE ) );
    ptrs.resize( M_dec );
    for( int m = 0; m < M_dec; m++ )
      ptrs[m] = storage[m].data();
  };

  std::vector<std::vector<type>> bras_re_s, bras_im_s, kets_re_s, kets_im_s;
  std::vector<type*> bras_re, bras_im, kets_re, kets_im;
  make_buffer( bras_re_s, bras_re );
  make_buffer( bras_im_s, bras_im );
  make_buffer( kets_re_s, kets_re );
  make_buffer( kets_im_s, kets_im );

  std::vector<type> rand_k( SUBDIM );                // random vector inside the k-window

  std::vector<type>   r_data( 2 * nump, 0.0 ),
                      final_data( 2 * nump, 0.0 );
  std::vector<r_type> conv_R( 2 * D * R, 0.0 ),
                      E_points( nump, 0.0 );

  compute_E_points( E_points.data() );
  /*-------------------------------------------*/



  for( int d = 1; d <= D; d++ ){

    km_.lattice_Anderson_disorder();

    for( int r = 1; r <= R; r++ ){

      time_station_2 total_csrmv_time, total_FFTs_time, randVec_time;
      randVec_time.start();

      std::cout<<std::endl<< std::to_string( ( d - 1 ) * R + r ) + "/" + std::to_string( D * R ) + "-Vector/disorder realization;"<<std::endl;

      generate_window_vec( rand_k, r );

      std::fill( r_data.begin(), r_data.end(), type(0.0) );


      for( int s = 0; s < num_parts; s++ ){

        std::cout<< "    -Part: "<<s+1<<"/"<<num_parts<<std::endl;

        reset_buffer( bras_re.data() );
        reset_buffer( bras_im.data() );
        reset_buffer( kets_re.data() );
        reset_buffer( kets_im.data() );


        time_station_2 csrmv_time_bras;
        csrmv_time_bras.start();
        projected_polynomial_cycle( bras_re.data(), bras_im.data(), rand_k.data(), s, 0 );
        csrmv_time_bras.stop("\n           Bras cycle time:            ");
        total_csrmv_time += csrmv_time_bras;

        time_station_2 csrmv_time_kets;
        csrmv_time_kets.start();
        projected_polynomial_cycle( kets_re.data(), kets_im.data(), rand_k.data(), s, 1 );
        csrmv_time_kets.stop("\n           Kets cycle time:            ");
        total_csrmv_time += csrmv_time_kets;


        time_station_2 FFTs_time;
        FFTs_time.start();

        if( sym_formula_ == KUBO_GREENWOOD )
          Greenwood_FFTs_imag( bras_re.data(), bras_im.data(), kets_re.data(), kets_im.data(), r_data.data(), s );

        if( sym_formula_ == KUBO_BASTIN )
          Bastin_FFTs_imag( E_points.data(), bras_re.data(), bras_im.data(), kets_re.data(), kets_im.data(), r_data.data(), 1 );

        if( sym_formula_ == KUBO_SEA )
          Sea_FFTs_imag( E_points.data(), bras_re.data(), bras_im.data(), kets_re.data(), kets_im.data(), r_data.data(), 1 );

        FFTs_time.stop("           FFT operations time:        ");
        total_FFTs_time += FFTs_time;
      }

      total_csrmv_time.print_time_msg( "\n       Total CSRMV time:           ");
      total_FFTs_time.print_time_msg( "       Total FFTs time:            ");


      time_station_2 time_postProcess;
      time_postProcess.start();

      int realization = ( d - 1 ) * R + r;

      if( sym_formula_ == KUBO_GREENWOOD )
        update_data( E_points.data(), r_data.data(), final_data.data(), conv_R.data(), realization, run_dir, filename );

      if( sym_formula_ == KUBO_BASTIN )
        update_data_Bastin( E_points.data(), r_data.data(), final_data.data(), conv_R.data(), realization, run_dir, filename );

      if( sym_formula_ == KUBO_SEA )
        update_data_Sea( E_points.data(), r_data.data(), final_data.data(), conv_R.data(), realization, run_dir, filename );

      time_postProcess.stop( "       Post-processing time:       ");

      randVec_time.stop("       Total RandVec time:         ");
      std::cout<<std::endl;
    }
  }

  solver_station.stop("Total case execution time:              ");
}




// The vector generators size their output from the device's DIM_/SUBDIM_, which in real-space
// mode span the lattice. Run them with the window size instead, then restore the device sizes.
void Kubo_solver_projected::generate_window_vec( std::vector<type>& rand_k, int r ){

  device_vars& dv = km_.parameters();
  const size_t dim = dv.DIM_, subdim = dv.SUBDIM_;

  dv.DIM_ = dv.SUBDIM_ = km_.window_dim();
  vec_base_->generate_vec_im( rand_k.data(), r );
  dv.DIM_ = dim;
  dv.SUBDIM_ = subdim;
}



// Chebyshev recursion with the full real-space Hamiltonian, starting from a vector inside the k-window.
// vel_op = 0 (bras):  stores  - P T_n(H) P r
// vel_op = 1 (kets):  stores  v2 P T_n(H) P v1 r      (v1, v2 act inside the window)
void Kubo_solver_projected::projected_polynomial_cycle( type** poly_buffer_re, type** poly_buffer_im, type* rand_k, int s, int vel_op ){

  const int    M        = parameters_.M_,
               SUBDIM   = int(km_.window_dim());
  const size_t FULL_DIM = km_.lattice_dim();

  std::vector<type> vec( FULL_DIM ), p_vec( FULL_DIM ), pp_vec( FULL_DIM ),
                    k_vec( SUBDIM ), k_vel( SUBDIM ), tmp( parameters_.SECTION_SIZE_ );


  // Starting vector, built inside the window and sent to real space.
  if( vel_op == 1 )
    km_.k_vel_op( k_vec.data(), rand_k, parameters_.vel_dir_1_ );
  else
    for( int i = 0; i < SUBDIM; i++ )
      k_vec[i] = - rand_k[i]; //This minus sign is due to the CONJUGATION of applying both velocity operators to the KET side (as in Kubo_solver_filtered)

  km_.to_rSpace_pruned( pp_vec.data(), k_vec.data() );


  store_moment( 0, pp_vec.data(), k_vec, k_vel, tmp, poly_buffer_re, poly_buffer_im, s, vel_op );

  km_.Hr_ket( km_.a(), km_.b(), p_vec.data(), pp_vec.data() );
  store_moment( 1, p_vec.data(), k_vec, k_vel, tmp, poly_buffer_re, poly_buffer_im, s, vel_op );

  for( int m = 2; m < M; m++ ){
    km_.Hr_update_cheb( vec.data(), p_vec.data(), pp_vec.data() );
    store_moment( m, vec.data(), k_vec, k_vel, tmp, poly_buffer_re, poly_buffer_im, s, vel_op );

    if( ( m + 1 ) % 50 == 0 || m == M - 1 )
      std::cout << "\r        Computed: " << m+1 << "/" << M <<" moments."<< std::flush;
  }
}



void Kubo_solver_projected::store_moment( int m, const type* real_vec, std::vector<type>& k_vec, std::vector<type>& k_vel, std::vector<type>& tmp,
					  type** poly_buffer_re, type** poly_buffer_im, int s, int vel_op ){

  const int SUBDIM    = int(km_.window_dim()),
            num_parts = parameters_.num_parts_,
            sec_size  = SUBDIM / num_parts,
            length    = sec_size + ( s == num_parts - 1 ? SUBDIM % num_parts : 0 );

  km_.to_kSpace_pruned( k_vec.data(), real_vec );        // P |phi_m>

  const type* src = k_vec.data();
  if( vel_op == 1 ){
    km_.k_vel_op( k_vel.data(), k_vec.data(), parameters_.vel_dir_2_ );
    src = k_vel.data();
  }

#pragma omp parallel for
  for( int i = 0; i < length; i++ )
    tmp[i] = src[ s * sec_size + i ];

  accumulate_filtered_imag( m, tmp.data(), poly_buffer_re, poly_buffer_im, s );
}
