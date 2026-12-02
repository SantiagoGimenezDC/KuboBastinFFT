#include "Graphene_KaneMele.hpp"
#include <vector>
#include <algorithm>
#include<fstream>
#include <eigen3/Eigen/Eigenvalues>
#include<fftw3.h>
#include<omp.h>
#include "../Kubo_solver/time_station_2.hpp"





Graphene_KaneMele::Graphene_KaneMele(int is_k_space, r_type range, r_type stgr_str, r_type m_str, r_type rashba_str, r_type KM_str, r_type HLD_str, device_vars& parameters):
  // No coordinates, no damping array, and one disorder value per atom (2 per cell).
  Graphene(parameters, false, 2 * parameters.W_ * parameters.LE_, 0), stgr_str_(stgr_str), m_str_(m_str), rashba_str_(rashba_str), KM_str_(KM_str){
    
  this->parameters().DIM_*=4;
  this->parameters().SUBDIM_*=4;
  this->parameters().DIS_DIM_ = lattice_dim();

      
  if(this->parameters().C_==0)
    CYCLIC_BCs_=true;

  

  range_ = range;

  if( is_k_space == 1)
   k_space_ = true;
  else
   k_space_ = false;

  Eigen::Vector3d v1{ double(this->parameters().W_)* 0.5 * sqrt(3.0),   double(this->parameters().W_)* 3.0/2,  0 },
    v2{ -double(this->parameters().LE_)* 0.5 * sqrt(3.0),    double(this->parameters().LE_) * 3.0 /2,  0 },
	cross_p = v1.cross(v2);
      
  r_type Length = a0_ * sqrt( abs(cross_p(2))  );


  
  this->set_sysSubLength(Length);
  this->set_sysLength(Length);
      

  //values in eVs;
  r_type t            = t_standard_,
         stgr_str_2   = stgr_str_ ,
         m_str_2      = m_str_ ,
         rashba_str_2 = rashba_str_ ,
    KM_str_2     = -KM_str_ , //This matches Joaquin's KaneMele
         HLD_str_2    = HLD_str ;
  

  std::complex<r_type> R_PF    = type(0,1.0) * rashba_str_2 / 3.0 , 
                       KM_PF   = type(0,1.0) * KM_str_2 / (6.0 * sqrt(3.0) ) ,
                       HLD_PF  = type(0,1.0) * HLD_str_2 / (6.0 * sqrt(3.0) ) ;

  Eigen::Vector3d m{0.0,0.0,m_str_2};
  Eigen::Matrix4cd H_bare = Eigen::Matrix4cd::Zero(),
    H_stgr = Eigen::Matrix4d::Zero(),
    H_ex = Eigen::Matrix4d::Zero(),
    H_R_diag = Eigen::Matrix4d::Zero(),
    H_R_off_1 = Eigen::Matrix4d::Zero(),
    H_R_off_2 = Eigen::Matrix4d::Zero();

  H_bare(0,2) = t;
  H_bare(1,3) = t;


  H_stgr.block(0,0,2,2) = stgr_str_2 * Eigen::Matrix2cd::Identity();
  H_stgr.block(2,2,2,2) = - stgr_str_2 * Eigen::Matrix2cd::Identity();


  
  H_ex.block(0,0,2,2) = m[0] * sx + m[1] * sy + m[2] * sz;
  H_ex.block(2,2,2,2) = H_ex.block(0,0,2,2);



  
  H_R_diag.block(0,2,2,2)  = -R_PF * sx;


  H_R_off_1.block(0,2,2,2) = R_PF * ( sx - sqrt(3.0) * sy ) / 2.0;
  H_R_off_2.block(0,2,2,2) = R_PF * ( sx + sqrt(3.0) * sy ) / 2.0;

  /*
  std::cout<<sx<<std::endl;
  std::cout<<sy<<std::endl;
  std::cout<< H_R_diag + H_R_diag.adjoint() <<std::endl;  
  std::cout<< H_R_off_1 <<std::endl;  
  std::cout<< H_R_off_2 <<std::endl;  
  */

  
  Eigen::Matrix2cd id{{1,0}, {0, 1}};

  
  H_KM_.block(0,0,2,2) = KM_PF * sz ;
  H_KM_.block(2,2,2,2) = -KM_PF * sz ;


  H_HLD_.block(0,0,2,2) = HLD_PF * id ;
  H_HLD_.block(2,2,2,2) = -HLD_PF * id ;


  H_1_ = H_bare + H_stgr + H_ex + H_R_diag ;
  H_2_ = H_bare + H_R_off_1 + H_KM_ + H_HLD_;
  H_3_ = H_bare + H_R_off_2 + H_KM_.adjoint() + H_HLD_.adjoint();
  H_4_ = H_KM_ + H_HLD_;



  

  std::complex<double> I(0, 1);  // Imaginary unit

  
  H_k0_bare_(0, 2) = t_standard_; //removed the - sign???
  H_k0_bare_(1, 3) = t_standard_;
  
  H_k0_ex_ =  H_ex + H_stgr; // on-site terms, as in H_1_ for the real-space Hamiltonian

  H_k0_R_1_.block(0,2,2,2) = -R_PF * sx; //Compensating for the unexplained - sign; same on both next lines.
  H_k0_R_2_.block(0,2,2,2) = R_PF * (sx - sqrt3_ * sy) / 2.0;
  H_k0_R_3_.block(0,2,2,2) = R_PF * (sx + sqrt3_ * sy) / 2.0;
    
  H_k0_KM_.block( 0, 0, 2, 2 ) =  ( KM_PF * sz  );
  H_k0_KM_.block( 2, 2, 2, 2 ) = -( KM_PF * sz  );


  if(k_space_ || true){
    time_station_2 hamilt_time;

    hamilt_time.start();
		     
    this->build_Hk();


    
    hamilt_time.stop("     Hamiltonian setting up time:            ");    

    if( this->parameters().dis_str_ != 0.0  || true){
      size_t W = this->parameters().W_;
      size_t Le = this->parameters().LE_;

      int threads = omp_get_max_threads();

  
      fftw_plan_with_nthreads( threads );

      fft_input_  = (fftw_complex*) fftw_malloc(sizeof(fftw_complex) * W * Le );
      fft_output_ = (fftw_complex*) fftw_malloc(sizeof(fftw_complex) * W * Le );


      time_station_2 planning_time;
      planning_time.start();

      // Arrays are stored as [y][x] (index y*W + x, y < LE, x < W), so the slow dimension is LE.
      fftw_plan_FORWD_= fftw_plan_dft_2d(Le, W, fft_input_, fft_output_, FFTW_FORWARD, FFTW_MEASURE),
      fftw_plan_BACK_ = fftw_plan_dft_2d(Le, W, fft_input_, fft_output_, FFTW_BACKWARD, FFTW_MEASURE);
  
      planning_time.stop("       FFTW planning time:            ");
    }
  } 

  

  this->parameters().DOS_corr_ = 1.0 / ( Length * Length )  ; // 8.2 here should be the full bandwidth.
  

  
};


  


void Graphene_KaneMele::build_Hk(){
  size_t W = parameters().W_;
  size_t Le = parameters().LE_;
  size_t subdim = 0;
    

  std::vector<Eigen::Vector2d> nonZeroList;
  
  Eigen::Vector2d  dirac_1 = 2.0 * M_PI / ( 3.0 * a_ ) * Eigen::Vector2d(  1, 3.0/sqrt(3.0) );
  Eigen::Vector2d  dirac_2 = 2.0 * M_PI / ( 3.0 * a_ ) * Eigen::Vector2d( -1, 3.0/sqrt(3.0) );


  /*
  //#pragma omp parallel for
  for(size_t j=0; j<Le; j++){
    for(size_t i=0; i<W; i++){

      
      
      double kx = ( i * b1_(0) + j * b2_(0) ) / double(W),
	ky = ( i * b1_(1) + j * b2_(1) ) / double(Le);
      
      Eigen::Vector2d k_vec = Eigen::Vector2d(kx, ky);
    
      double dist_1 = ( k_vec - dirac_1 ).norm(),
	     dist_2 = ( k_vec - dirac_2 ).norm();

      if( dist_1 < range_ * b1_.norm() || dist_2 < range_ * b1_.norm() ){
	subdim++;
	nonZeroList_.push_back(Eigen::Vector2d(i, j));

      }
    }
    }
  */

  
  //==========================CHATGPT SCRIPT---------------------//
  std::vector<Eigen::Vector2d> local_lists[omp_get_max_threads()];

#pragma omp parallel
{
  int tid = omp_get_thread_num();
  std::vector<Eigen::Vector2d>& my_list = local_lists[tid];

  size_t local_subdim = 0;

  #pragma omp for collapse(2)
  for (size_t j = 0; j < Le; j++) {
    for (size_t i = 0; i < W; i++) {

      double kx = i * b1_(0) / W + j * b2_(0) / Le,
             ky = i * b1_(1) / W + j * b2_(1) / Le;

      Eigen::Vector2d k_vec(kx, ky);

      double dist_1 = (k_vec - dirac_1).norm(),
             dist_2 = (k_vec - dirac_2).norm();

      if (dist_1 < range_ * b1_.norm() || dist_2 < range_ * b1_.norm()) {
        local_subdim++;
        my_list.push_back(Eigen::Vector2d(i, j));
      }
    }
  }
}

subdim = 0;
nonZeroList_.clear();

// Merge all thread-local results
for (int t = 0; t < omp_get_max_threads(); ++t) {
  subdim += local_lists[t].size();
  nonZeroList_.insert(nonZeroList_.end(), local_lists[t].begin(), local_lists[t].end());
}
//================================END CHATGPT SCRIPT ================================//


    // In k-space mode the vectors live in the k-window; in real space they span the lattice.
    // The window size is always available as window_dim().
    parameters().SUBDIM_ = k_space_ ? 4 * subdim : lattice_dim();

    H_k_cut_.resize(4, subdim*4);
    v_k_x_cut_.resize(4, subdim*4);
    v_k_y_cut_.resize(4, subdim*4);


    
#pragma omp parallel for    
    for (size_t i = 0; i < nonZeroList_.size(); i++) {
      const auto& vec = nonZeroList_[i]; 
      size_t i2 = vec(0);
      size_t j2 = vec(1);


      H_k_cut_.block(0, i * 4, 4, 4) = this->Hk_single(Eigen::Vector2d(i2,j2));

      Eigen::MatrixXcd vk = vk_single( Eigen::Vector2d(i2,j2) );
      v_k_x_cut_.block(0, i * 4, 4, 4) = vk.block(0,0,4,4);
      v_k_y_cut_.block(0, i * 4, 4, 4) = vk.block(0,4,4,4);
    }


  
  

  Eigen::Vector3d v1{ double(this->parameters().W_* 0.5 * sqrt(3.0) ),   double(this->parameters().W_) * 3.0/2.0,  0 },
                  v2{ -double(this->parameters().LE_* 0.5 * sqrt(3.0)),    double(this->parameters().LE_) * 3.0 /2.0,  0 },
	          cross_p = v1.cross(v2);
      
  r_type Length = a0_ * sqrt( abs(cross_p(2)) );


  std::cout<< "k-window:  "<<4 * subdim<<" states"<<std::endl;
  std::cout<< "SUBDIM:  "<<this->parameters().SUBDIM_<<std::endl;
  std::cout<< "DIM:  "<< this->parameters().DIM_<<std::endl;
  std::cout<< "DIS_DIM:  "<< this->parameters().DIS_DIM_<<std::endl;
  std::cout<< "AREA:  "<< Length * Length <<std::endl;



  if( this->parameters().dis_str_ != 0.0 && k_space_ ){   // work vectors of the k-space Hamiltonian only
    eig_ket_re_.resize( lattice_dim() );
    eig_ket_re_sub_.resize(window_dim());
  }


  // this->set_sysSubLength(Length * sqrt(double(this->parameters().SUBDIM_)/double(this->parameters().DIM_)));
  //this->set_sysLength(Length  * sqrt(double(this->parameters().SUBDIM_)/double(this->parameters().DIM_)));

  double a = this->a();


    
  parameters().DIM_ = k_space_ ? 4 * subdim : lattice_dim();

  

}



void Graphene_KaneMele::diagonalize_kSpace(){

  int W = parameters().W_;
  int Le = parameters().LE_;
  int subdim = 0;
    
  eigenvalues_k_.resize( W * Le * 4);
  U_k_.resize(4, W*Le*4);
  H_k_.resize(4, W*Le*4);

  v_k_x_.resize(4, W*Le*4);
  v_k_y_.resize(4, W*Le*4);


  std::vector<Eigen::Vector2d> nonZeroList;
  
  Eigen::Vector2d  dirac_1 = 2.0 * M_PI / ( 3.0 * a_ ) * Eigen::Vector2d(  1, 3.0/sqrt(3.0) );
  Eigen::Vector2d  dirac_2 = 2.0 * M_PI / ( 3.0 * a_ ) * Eigen::Vector2d( -1, 3.0/sqrt(3.0) );

  /*
    k_points_2 = np.zeros((grid_size*grid_size,2))
        
    for y in range(grid_size ):
        for x in range(grid_size):
            new_vec = x * b1 / grid_size + y * b2 / grid_size
            dist1 = np.abs(new_vec - dirac_1)
            dist2 = np.abs(new_vec - dirac_2)
  */
		
  //#pragma omp parallel for
  for(int j=0; j<Le; j++){
    for(int i=0; i<W; i++){

      
      double kx = i * b1_(0) / W + j * b2_(0) / Le,
             ky = i * b1_(1) / W + j * b2_(1) / Le;
      
      Eigen::Vector2d k_vec = Eigen::Vector2d(kx, ky);
    
      double dist_1 = (k_vec - dirac_1).norm(),
	dist_2 = (k_vec - dirac_2).norm(),
	nullify=0.0;

      




      if( dist_1 < range_ * b1_.norm() || dist_2 < range_* b1_.norm() ){
        nullify = 1.0;
	subdim++;
      }
	
      H_k_.block( 0, ( i + j * W ) * 4, 4, 4 ) = nullify * this->Hk_single(Eigen::Vector2d(i,j));
      
      eigenSol sol = Uk_single(Eigen::Vector2d(i,j));
      eigenvalues_k_.segment((i+j*W)*4, 4) = nullify * sol.eigenvalues_;
      U_k_.block( 0, (i+j*W)*4, 4, 4 ) = nullify * sol.Uk_ ;
      H_k_.block( 0, (i+j*W)*4, 4, 4 ) = nullify * this->Hk_single(Eigen::Vector2d(i,j));
      
      //       std::cout<< sol.Uk_.adjoint()   *  this->Hk_single(Eigen::Vector2d(i,j))   *   sol.Uk_  <<std::endl<<std::endl<<std::endl;
      //       std::cout<< this->Hk_single(Eigen::Vector2d(i,j))  <<std::endl<<std::endl<<std::endl;

      
      
      Eigen::MatrixXcd vk = vk_single( Eigen::Vector2d(i,j) );
      v_k_x_.block( 0, (i+j*W)*4, 4, 4 ) = nullify*vk.block(0,0,4,4);
      v_k_y_.block( 0, (i+j*W)*4, 4, 4 ) = nullify*vk.block(0,4,4,4);

    }
  }

  parameters().SUBDIM_ = 4 * subdim;

    
};







void Graphene_KaneMele::k_vel_op_x (type* ket, type* p_ket){

  size_t W = parameters().W_,
    Le = parameters().LE_,
    SUBDIM = parameters().SUBDIM_;

  Eigen::Map<Eigen::VectorXcd> eig_ket(ket,SUBDIM),
    eig_p_ket(p_ket, SUBDIM);
  
  #pragma omp parallel for
  for(size_t j=0; j<Le; j++)
    for(size_t i=0; i<W; i++)
      //Eigen::Matrix4cd H_band = eigenvalues_k_.segment( ( i + j * W ) * 4, 4 ).asDiagonal(); //( H_band - b * Id ) / a   *   eig_p_ket.segment( ( i + j * W ) * 4, 4 ); //
      eig_ket.segment( ( i + j * W ) * 4, 4 ) = v_k_x_.block( 0, ( i + j * W ) * 4, 4, 4 )   *   eig_p_ket.segment( ( i + j * W ) * 4, 4 );
      
   
};




void Graphene_KaneMele::k_vel_op_y (type* ket, type* p_ket){

  size_t W = parameters().W_,
    Le = parameters().LE_,
    SUBDIM = parameters().SUBDIM_;

  Eigen::Map<Eigen::VectorXcd> eig_ket(ket,SUBDIM),
    eig_p_ket(p_ket, SUBDIM);

  
  #pragma omp parallel for
  for(size_t j=0; j<Le; j++)
    for(size_t i=0; i<W; i++)
      //Eigen::Matrix4cd H_band = eigenvalues_k_.segment( ( i + j * W ) * 4, 4 ).asDiagonal(); //( H_band - b * Id ) / a   *   eig_p_ket.segment( ( i + j * W ) * 4, 4 ); //
      eig_ket.segment( ( i + j * W ) * 4, 4 ) = v_k_y_.block( 0, ( i + j * W ) * 4, 4, 4 )   *   eig_p_ket.segment( ( i + j * W ) * 4, 4 );
      
   
};






void Graphene_KaneMele::Hk_ket_cut (r_type a, r_type b, type* ket, type* p_ket){

  size_t SUBDIM = window_dim(),
    DIS_DIM = lattice_dim();
  r_type * disorder_potential = dis();


  
  Eigen::Map<Eigen::VectorXcd>
    eig_ket(ket,SUBDIM),
    eig_p_ket(p_ket, SUBDIM);
  
  const Eigen::Matrix4cd Id = Eigen::Matrix4cd::Identity();


  
#pragma omp parallel for  
  for (size_t i = 0; i < nonZeroList_.size(); i++) 
      eig_ket.segment( i * 4, 4 ) = ( H_k_cut_.block( 0, i* 4, 4, 4 ) + b * Id ) / a   *   eig_p_ket.segment( i * 4, 4 );

  
    if(this->parameters().dis_str_ != 0.0 ){
      eig_ket_re_.setZero();
      to_rSpace_pruned(eig_ket_re_.data(), eig_p_ket.data());  

    #pragma omp parallel for
      for(size_t i = 0; i < DIS_DIM/2; i++){
        eig_ket_re_[2*i] = disorder_potential[i] * eig_ket_re_[2*i] / a;
        eig_ket_re_[2*i+1] = disorder_potential[i] * eig_ket_re_[2*i+1] / a;
      }
      to_kSpace_pruned(eig_ket_re_sub_.data(), eig_ket_re_.data());

    eig_ket += eig_ket_re_sub_;

  }
  
};







void Graphene_KaneMele::Hk_update_cheb_cut (type* ket, type* p_ket, type* pp_ket){

  size_t SUBDIM = window_dim(),
    DIS_DIM = lattice_dim();

  r_type a = this->a();
  r_type b = this->b(); 


  Eigen::Map<Eigen::VectorXcd>
    eig_ket(ket,SUBDIM),
    eig_p_ket(p_ket, SUBDIM),
    eig_pp_ket(pp_ket, SUBDIM);
  
  const Eigen::Matrix4cd Id = Eigen::Matrix4cd::Identity();



  #pragma omp parallel for  
  for (size_t i = 0; i < nonZeroList_.size(); i++) 
      eig_ket.segment( i * 4, 4 ) = 2.0 * ( H_k_cut_.block( 0, i* 4, 4, 4 ) + b * Id ) / a   *   eig_p_ket.segment( i * 4, 4 ) - eig_pp_ket.segment( i * 4, 4 ) ;


  

  if(this->parameters().dis_str_ != 0.0 ){
    r_type * disorder_potential = dis();
    eig_ket_re_.setZero();
    to_rSpace_pruned(eig_ket_re_.data(), eig_p_ket.data());  

    #pragma omp parallel for
    for(size_t i = 0; i < DIS_DIM/2; i++){
      eig_ket_re_[2*i] = disorder_potential[i] * eig_ket_re_[2*i] / a;
      eig_ket_re_[2*i+1] = disorder_potential[i] * eig_ket_re_[2*i+1] / a;
    }

    to_kSpace_pruned(eig_ket_re_sub_.data(), eig_ket_re_.data());


    eig_ket += 2.0 * eig_ket_re_sub_;
  }

  
  eig_pp_ket = eig_p_ket;
  eig_p_ket = eig_ket;
 
};





void Graphene_KaneMele::k_vel_op_x_cut (type* ket, type* p_ket){

  size_t SUBDIM = window_dim();

  Eigen::Map<Eigen::VectorXcd> eig_ket(ket,SUBDIM),
    eig_p_ket(p_ket, SUBDIM);



#pragma omp parallel for  
  for (size_t i = 0; i < nonZeroList_.size(); i++)
    eig_ket.segment( i * 4, 4 ) = v_k_x_cut_.block( 0, i* 4, 4, 4 )  *   eig_p_ket.segment( i * 4, 4 );
  
 
};




void Graphene_KaneMele::k_vel_op_y_cut(type* ket, type* p_ket){

  size_t SUBDIM = window_dim();

  Eigen::Map<Eigen::VectorXcd> eig_ket(ket,SUBDIM),
    eig_p_ket(p_ket, SUBDIM);


#pragma omp parallel for  
  for (size_t i = 0; i < nonZeroList_.size(); i++)
    eig_ket.segment( i * 4, 4 ) = v_k_y_cut_.block( 0, i * 4, 4, 4 )   *   eig_p_ket.segment( i * 4, 4 );
  
 
};



Eigen::Matrix4cd Graphene_KaneMele::Hk_single(Eigen::Vector2d k) {
    
    std::complex<double> I(0, 1);  // Imaginary unit

    size_t W  = parameters().W_;
    size_t Le = parameters().LE_;
    
    // Components of k-vector
    double kx = k(0) * b1_(0) / W + k(1) * b2_(0) / Le,
           ky = k(0) * b1_(1) / W + k(1) * b2_(1) / Le;

    // Nearest-neighbor hopping phase factors
    std::complex<double> gamma1 = exp( I * ( kx * d1_(0) + ky * d1_(1) ) );
    std::complex<double> gamma2 = exp( I * ( kx * d2_(0) + ky * d2_(1) ) );
    std::complex<double> gamma3 = exp( I * ( kx * d3_(0) + ky * d3_(1) ) );

    std::complex<double> gamma4 = exp( I * ( kx * d4_(0) + ky * d4_(1) ) );
    std::complex<double> gamma5 = exp( I * ( kx * d5_(0) + ky * d5_(1) ) );
    std::complex<double> gamma6 = exp( I * ( kx * d6_(0) + ky * d6_(1) ) );

    
    
    // Hamiltonian H_k
    Eigen::Matrix4cd H_k   = Eigen::Matrix4cd::Zero(),
                     H_k_R = Eigen::Matrix4cd::Zero();

    H_k_R  = H_k0_R_1_ * gamma3;
    H_k_R += H_k0_R_2_ * gamma1;
    H_k_R += H_k0_R_3_ * gamma2; 

    H_k  = H_k0_ex_;
    H_k += H_k0_bare_ * ( gamma1 + gamma2 + gamma3 );
    H_k += H_k_R;
    H_k += H_k0_KM_   * ( gamma4 + gamma5 + gamma6 );

    
    
    Eigen::Matrix4cd H_k_adj = H_k.adjoint(); 
    H_k = H_k  + H_k_adj; 


    
    return H_k;  
}




Eigen::MatrixXcd Graphene_KaneMele::vk_single(Eigen::Vector2d k) {
    
    std::complex<double> I(0, 1);  // Imaginary unit

    size_t W  = parameters().W_;
    size_t Le = parameters().LE_;
    
    // Components of k-vector
    double kx = k(0) * b1_(0) / W + k(1) * b2_(0) / Le,
           ky = k(0) * b1_(1) / W + k(1) * b2_(1) / Le;

    // Nearest-neighbor hopping phase factors
    std::complex<double> gamma1 = exp( I * ( kx * d1_(0) + ky * d1_(1) ) );
    std::complex<double> gamma2 = exp( I * ( kx * d2_(0) + ky * d2_(1) ) );
    std::complex<double> gamma3 = exp( I * ( kx * d3_(0) + ky * d3_(1) ) );

    std::complex<double> gamma4 = exp( I * ( kx * d4_(0) + ky * d4_(1) ) );
    std::complex<double> gamma5 = exp( I * ( kx * d5_(0) + ky * d5_(1) ) );
    std::complex<double> gamma6 = exp( I * ( kx * d6_(0) + ky * d6_(1) ) );

    
    
    // Hamiltonian H_k
    Eigen::MatrixXcd v_k   = Eigen::MatrixXcd::Zero(4,8),
                     v_k_R = Eigen::MatrixXcd::Zero(4,8);


    
    v_k_R.block(0,0,4,4)  = I * d3_(0) * H_k0_R_1_ * gamma3;
    v_k_R.block(0,0,4,4) += I * d1_(0) * H_k0_R_2_ * gamma1;
    v_k_R.block(0,0,4,4) += I * d2_(0) * H_k0_R_3_ * gamma2; 

    //H_k  = H_k0_ex_;
    v_k.block(0,0,4,4)  = I * H_k0_bare_ * ( d1_(0) * gamma1 + d2_(0) * gamma2 + d3_(0) * gamma3 );
    v_k.block(0,0,4,4) += v_k_R.block(0,0,4,4);
    v_k.block(0,0,4,4) += I * H_k0_KM_   * ( d4_(0) * gamma4 + d5_(0) * gamma5 + d6_(0) * gamma6 );

    
    
    Eigen::Matrix4cd v_k_adj = v_k.block(0,0,4,4).adjoint(); 
    v_k.block(0,0,4,4) = -(v_k.block(0,0,4,4)  + v_k_adj); //Minus sign?? 




    
    v_k_R.block(0,4,4,4)  = I * d3_(1) * H_k0_R_1_ * gamma3;
    v_k_R.block(0,4,4,4) += I * d1_(1) * H_k0_R_2_ * gamma1;
    v_k_R.block(0,4,4,4) += I * d2_(1) * H_k0_R_3_ * gamma2; 

    //H_k  = H_k0_ex_;
    v_k.block(0,4,4,4)  = I * H_k0_bare_ * ( d1_(1) * gamma1 + d2_(1) * gamma2 + d3_(1) * gamma3 );
    v_k.block(0,4,4,4) += v_k_R.block(0,4,4,4);
    v_k.block(0,4,4,4) += I * H_k0_KM_   * ( d4_(1) * gamma4 + d5_(1) * gamma5 + d6_(1) * gamma6 );

    
    
    v_k_adj = v_k.block(0,4,4,4).adjoint(); 
    v_k.block(0,4,4,4) = v_k.block(0,4,4,4)  + v_k_adj; 
    

        

    
    return v_k;  
}




void Graphene_KaneMele::J (type* ket, type* p_ket, int dir){
  J( ket, p_ket, dir, this->parameters().SUBDIM_ );
}


// Spin operator (sx, sy, sz for dir 0, 1, 2) on each site; size is the vector length.
// It acts the same way on real-space and window vectors (4 orbitals per site or k-point).
void Graphene_KaneMele::J (type* ket, type* p_ket, int dir, size_t size){

  const size_t SUBDIM = size;
  

  
  Eigen::Matrix2cd sx{{0,1},{1,0}}, sy{{0,type(0,-1.0)}, {type(0,1), 0}}, sz{{1,0}, {0, -1}}, chosen_dir; 

  if(dir==0)
    chosen_dir = sx; 

  if(dir==1)
    chosen_dir = sy; 
  
  if(dir==2)
    chosen_dir = sz;
  

  Eigen::Map<Eigen::VectorXcd> eig_ket(ket,SUBDIM),
    eig_p_ket(p_ket, SUBDIM);


 


#pragma omp parallel for 
 for(size_t i=0; i<SUBDIM/4; i++){
    
     eig_ket.segment(4*i,2)   =  chosen_dir * eig_p_ket.segment(4*i,2);
     eig_ket.segment(4*i+2,2) =  chosen_dir * eig_p_ket.segment(4*i+2,2);
 
    }

  /*
  int C   = this->parameters().C_,
      Le  = this->parameters().LE_,
      W   = this->parameters().W_;

#pragma omp parallel for 
 for(int j=0; j<Le; j++){
    for(int i=0; i<W; i++){      
      int n1 = ( ( j + C ) * W + i ) * 4;

      eig_ket.segment(n1,2)   =  chosen_dir * eig_p_ket.segment(n1,2);
      eig_ket.segment(n1+2,2) =  chosen_dir * eig_p_ket.segment(n1+2,2);
 
    }
    }*/
};


void Graphene_KaneMele::traceover(type* traced, type* full_vec, int s, int num_reps){
  size_t subDim = this->parameters().SUBDIM_,
      C   = this->parameters().C_,
      W   = this->parameters().W_,
      sec_size = subDim/num_reps,
      buffer_length = sec_size;
	
  if( s == num_reps-1 )
      buffer_length += subDim % num_reps;

  
 

  

  
  if(k_space_ && this->parameters().dis_str_ !=0 && false ){
    
#pragma omp parallel for  
  for (size_t i = s * sec_size/4; i < size_t(buffer_length)/4; i++ ) {
    const auto& vec = nonZeroList_[i]; 
    size_t i2 = vec(0);
    size_t j2 = vec(1);


    for(size_t j = 0; j < 4; j++)
      traced[ i*4 + j - s * sec_size ] = full_vec[ ( i2 + j2 * W ) * 4 + j ];

  }
}
  else{
      
#pragma omp parallel for 
      for(size_t i=0;i<buffer_length;i++)
        traced[i] = full_vec[s*sec_size + i+C*W];

  }
    
};



 
// Maps a freshly generated random vector (rand_vec_dim() entries, indexed like the lattice:
// (y * W + x) * 4 + orbital) to the basis the recursion works in.
//
// k_space_vector = false: the vector is a real-space vector (Complex_Phase, ...).
//   real-space mode: used as is.
//   k-space mode:    Fourier-transformed, keeping the k-window entries.
// k_space_vector = true: the vector is already a k-space vector (projected_FullTrace: one spinor
//   component per k-point, unit modulus, so a clean trace is exact with 4 vectors).
//   real-space mode: transformed k -> r.
//   k-space mode:    the k-window entries are kept, with no transform.
// Either way, with the same seed a full-window k-space run uses the same vector as a real-space run.
void Graphene_KaneMele::prepare_random_vector(type* r_vec, bool k_space_vector){

  if( !k_space_ ){
    if( k_space_vector )
      to_kSpace( r_vec, r_vec, 1 );   // dir = 1: k -> r
    return;
  }

  const size_t window = window_dim(), lattice = lattice_dim(), W = this->parameters().W_;
  std::vector<type> k_vec( window );

  if( k_space_vector ){
#pragma omp parallel for
    for( size_t i = 0; i < nonZeroList_.size(); i++ ){
      const size_t i2 = nonZeroList_[i](0), j2 = nonZeroList_[i](1);
      for( size_t orb = 0; orb < 4; orb++ )
        k_vec[ i * 4 + orb ] = r_vec[ ( i2 + j2 * W ) * 4 + orb ];
    }
  }
  else
    to_kSpace_pruned( k_vec.data(), r_vec );

  std::copy( k_vec.begin(), k_vec.end(), r_vec );
  std::fill( r_vec + window, r_vec + lattice, type(0.0) );
}


void Graphene_KaneMele::rearrange_initial_vec(type* r_vec){ prepare_random_vector( r_vec, false ); }



















void Graphene_KaneMele::Uk_ket ( type* ket, type* p_ket){

  size_t W = parameters().W_,
    Le = parameters().LE_,
    SUBDIM = parameters().SUBDIM_;

  Eigen::Map<Eigen::VectorXcd> eig_ket(ket,SUBDIM),
    eig_p_ket(p_ket, SUBDIM);


  #pragma omp parallel for
  for(size_t j=0; j<Le; j++)
    for(size_t i=0; i<W; i++)
      eig_ket.segment( ( i + j * W ) * 4, 4 ) =  U_k_.block( 0, ( i + j * W ) * 4, 4, 4 )    *   eig_p_ket.segment( ( i + j * W ) * 4, 4 );
    
};


eigenSol Graphene_KaneMele::Uk_single(Eigen::Vector2d k) {

  Eigen::Matrix4cd H_k = this->Hk_single(k), U_k;
  eigenSol solution;


  Eigen::SelfAdjointEigenSolver<Eigen::Matrix4cd> solver(H_k);

  solution.eigenvalues_ = solver.eigenvalues();
  U_k = solver.eigenvectors();

  // for(int i = 0; i<4;i++)
  //  U_k.col(i).normalize();
  
  solution.Uk_ = U_k;

  // std::cout<< U_k.col(0).norm()<<" "<<U_k.col(1).norm()<<"  "<< U_k.col(2).norm() <<std::endl<<std::endl;  
  // std::cout<< solution.Uk_.adjoint()   *  H_k   *   solution.Uk_  <<std::endl<<std::endl<<std::endl;  
  
  return solution;
};





void Graphene_KaneMele::print_hamiltonian(){
  size_t dim = this->parameters().DIM_;
  size_t DIM = this->parameters().DIM_;

  Eigen::MatrixXcd H_r(dim,dim), H_r_2(dim,dim), S(dim,dim);

  std::ofstream dataP;
  dataP.open("vx_diff.txt");

  
    for(size_t j=0;j<dim;j++){
      for(size_t i=0;i<dim;i++){

	Eigen::Vector<std::complex<double>, -1>
	  term_i=Eigen::Vector<std::complex<double>, -1>::Zero(DIM),
	  tmp=term_i,
	  term_j=term_i,
	  null=Eigen::Vector<std::complex<double>, -1>::Zero(DIM);

	
	Eigen::Matrix<std::complex<double>, -1, 1>  null2=Eigen::Matrix<std::complex<double>, -1, 1>::Zero(DIM);
	term_i(i)=1;
	term_j(j)=1;


	Eigen::Vector<std::complex<double>, -1> term_i_2=term_i, term_j_2=term_j;



	
	
	//this->Hr_ket(1.0, 0.0, tmp.data(),term_j.data());
        //this->Hr_update_cheb(tmp.data(),term_j.data(),null.data());
	
	//vel_op_x(tmp.data(),term_j.data());
        vel_op_y(tmp.data(),term_j.data());
	std::complex<double> termy = term_i.dot(tmp);

	 H_r(i,j)=termy;


	to_kSpace_pruned(term_j_2.data(), term_j_2.data());
	//this->Hk_ket_cut(1.0, 0.0, tmp.data(),term_j_2.data()); //k_vel_op_x_cut(tmp.data(),term_j_2.data());//
	//this->Hk_update_cheb_cut(tmp.data(),term_j_2.data(),null2.data());
	k_vel_op_y_cut(tmp.data(),term_j_2.data());
        //k_vel_op_y_cut(tmp.data(),term_j_2.data());
	
	to_rSpace_pruned(tmp.data(), tmp.data());
	
	std::complex<double> termy2 = term_i_2.dot(tmp);

	std::complex<double> res =   termy - termy2 ; 
       	if(abs(real(res)) < 0.00001)
	  res = std::complex<double>(0.0, imag(res));
	if(abs(imag(res)) < 0.00001)
	  res = std::complex<double>(real(res), 0.0);
	
	//if(abs(termy2-termy)>0.0000001)
	  H_r_2(i,j)=res;
      }
    }

    dataP<<H_r_2;

    std::cout<<"IS ZERO??  "<<H_r_2.norm()<<std::endl;
    std::cout<<(H_r-H_r.adjoint()).norm()<<std::endl;
  dataP.close();

  }



// Zeroes components of ket according to projector_option_ (0: nothing). Same results as the previous
// version, without building a DIM x DIM sparse matrix (whose int indices overflow on large lattices).
// Note: options 3 and 4 zero (roughly) the first half of the vector, not one sublattice per cell.
void Graphene_KaneMele::projector(type* ket ){

  const size_t DIM = parameters().DIM_;
  const int option = parameters().projector_option_;

  if( option == 1 )//spin up
#pragma omp parallel for
    for( size_t i = 0; i < DIM; i++ )
      if( i % 2 == 0 )
	ket[i] = 0.0;

  if( option == 2 )//spin down
#pragma omp parallel for
    for( size_t i = 0; i < DIM; i++ )
      if( (i+1) % 2 == 0 )
	ket[i] = 0.0;

  if( option == 3 )//A sublattice
    for( size_t i = 0; i < DIM/2; i++ )
      if( i % 2 == 0 ){
	ket[i] = 0.0;
	ket[i+1] = 0.0;
      }

  if( option == 4 )//B sublattice
    for( size_t i = 0; i < DIM/2; i++ )
      if( (i+1) % 2 == 0 ){
	ket[i] = 0.0;
	ket[i+1] = 0.0;
      }
};  

/*
void Graphene_KaneMele::rearrange_initial_vec(type r_vec[]){ //supe duper hacky
  int Dim = this->parameters().DIM_,
    subDim = this->parameters().SUBDIM_;

  int C   = this->parameters().C_,
      Le  = this->parameters().LE_,
      W   = this->parameters().W_;

  type tmp[subDim];

#pragma omp parallel for
    for(int n=0;n<subDim;n++)
      tmp[n]=r_vec[n];

#pragma omp parallel for
    for(int n=0;n<Dim;n++)
      r_vec[n] = 0;
        

#pragma omp parallel for
    for(int n=0;n<2*Le*W;n++)
      r_vec[2*C*W + n ]=tmp[ n];

}
*/



void Graphene_KaneMele::to_kSpace(type ket[], const type p_ket[], int dir) {
  
  size_t num_subvectors = 4;
  size_t W = this->parameters().W_,
      LE = this->parameters().LE_;
  
  double norm = std::sqrt( double(W) * double(LE));

  for (size_t i = 0; i < num_subvectors; i++) {       
  
#pragma omp parallel for
      for (size_t y = 0; y < LE; y++) {
          for (size_t x = 0; x < W; x++) {
	    if( ( i == 2 || i == 3 ) && dir == 1 ){
	      double ky = x * b1_(1) / double(W) + y * b2_(1) / double(LE);
	      type phase = std::exp(std::complex<double>(0, -a0_ * ky ) );

	      fft_input_[y * W + x][0] = ( p_ket[ ( y * W + x ) * num_subvectors + i] * phase ).real(); 
              fft_input_[y * W + x][1] = ( p_ket[ ( y * W + x ) * num_subvectors + i] * phase).imag(); 
	    }
	    else{
	      fft_input_[y * W + x][0] = p_ket[ ( y * W + x ) * num_subvectors + i ].real(); 
              fft_input_[y * W + x][1] = p_ket[ ( y * W + x ) * num_subvectors + i ].imag(); 
	    }
	 }
      }
      
      if( dir == 1 )
         fftw_execute(fftw_plan_BACK_); 
      if( dir == -1 )
         fftw_execute(fftw_plan_FORWD_);
      
#pragma omp parallel for
    for (size_t y = 0; y < LE; y++) 
      for (size_t x = 0; x < W ; x++) {
	std::complex<double> res = std::complex<double> (fft_output_[y * W + x][0], fft_output_[y * W + x][1]);
	if( ( i == 2 || i == 3 ) && dir == -1 ){
	  double ky = x * b1_(1) / double(W) + y * b2_(1) / double(LE);
	  type phase = std::exp(std::complex<double>(0, -a0_ * ky ) );

	  
	  res *= conj(phase);
	}
	
	ket[ ( y * W + x ) * num_subvectors + i] =  res / norm;
      }
  }
}


void Graphene_KaneMele::to_rSpace_pruned(type ket[], const type p_ket[]) {
  
  size_t num_subvectors = 4;
  size_t W = this->parameters().W_,
    LE = this->parameters().LE_,
    SUBDIM = window_dim();
  
  double norm = std::sqrt( double(W) * double(LE));

  
  for (size_t i = 0; i < num_subvectors; i++) {       
  
#pragma omp parallel for
    for(size_t i=0; i<W*LE;i++){//Its not clear to me if I have to reinitilize input all times.
      fft_input_[i][0] = 0.0;
      fft_input_[i][1] = 0.0;
    }


  
#pragma omp parallel for
    for (size_t ks = 0; ks < SUBDIM/4; ks++ ) {
      const auto& vec = nonZeroList_[ks]; 
      size_t kx = vec(0);
      size_t ky = vec(1);

      if( ( i == 2 || i == 3 ) ){
	double k_phase = kx * b1_(1) / double(W) + ky * b2_(1) / double(LE);
	type phase = std::exp(std::complex<double>(0, -a0_ * k_phase ) );


	fft_input_[ky * W + kx][0] = ( p_ket[ ks * num_subvectors + i] * phase ).real(); 
	fft_input_[ky * W + kx][1] = ( p_ket[ ks * num_subvectors + i] * phase ).imag(); 
      }
      else{
	fft_input_[ky * W + kx][0] = p_ket[ ks * num_subvectors + i ].real(); 
	fft_input_[ky * W + kx][1] = p_ket[ ks * num_subvectors + i ].imag(); 
      }
    }

    


    fftw_execute(fftw_plan_BACK_);


      
#pragma omp parallel for
    for (size_t y = 0; y < LE; y++) 
      for (size_t x = 0; x < W ; x++) {
	std::complex<double> res = std::complex<double> (fft_output_[y * W + x][0], fft_output_[y * W + x][1]);	
	ket[ ( y * W + x ) * num_subvectors + i] =  res / norm;
      }
  }
}




void Graphene_KaneMele::to_kSpace_pruned(type ket[], const type p_ket[]) {
  
  size_t num_subvectors = 4;
  size_t W = this->parameters().W_,
    LE = this->parameters().LE_,
    SUBDIM = window_dim();
  
  double norm = std::sqrt( double(W) * double(LE));


  for (size_t i = 0; i < num_subvectors; i++) {       

#pragma omp parallel for
    for (size_t y = 0; y < LE; y++) {
          for (size_t x = 0; x < W; x++) {
	      fft_input_[y * W + x][0] = p_ket[ ( y * W + x ) * num_subvectors + i ].real(); 
              fft_input_[y * W + x][1] = p_ket[ ( y * W + x ) * num_subvectors + i ].imag(); 
	  }
    }

    fftw_execute(fftw_plan_FORWD_);    
    


      
      
#pragma omp parallel for
    for (size_t ks = 0; ks < SUBDIM/4; ks++ ) {
      const auto& vec = nonZeroList_[ks]; 
      size_t kx = vec(0);
      size_t ky = vec(1);

      std::complex<double> res = std::complex<double> (fft_output_[ky * W + kx][0], fft_output_[ky * W + kx][1]);
      if( ( i == 2 || i == 3 )  ){
	  double k_phase = kx * b1_(1) / double(W) + ky * b2_(1) / double(LE);
	  type phase = std::exp(std::complex<double>(0, -a0_ * k_phase ) );

	  res *= conj(phase);

      }
      ket[ ks * num_subvectors + i] =  res / norm;
    }
  }
}









void Graphene_KaneMele::Hr_ket (r_type a, r_type b, type* ket, type* p_ket){

  size_t Le = this->parameters().LE_,
    W  = this->parameters().W_,
    Dim = this->lattice_dim();

  
  r_type b_a = b/a;


  Eigen::Matrix4cd Id = Eigen::Matrix4d::Identity(),H_1, H_2, H_3, H_4;

  H_1 = H_1_/a;   // the shift b/a is added once, below
  H_2 = H_2_/a;
  H_3 = H_3_/a;
  H_4 = H_4_/a;


  //r_type *dmp_op = damp_op();  
  r_type * disorder_potential = dis();

  Eigen::Map<Eigen::VectorXcd> eig_ket(ket,Dim),
    eig_p_ket(p_ket, Dim);

    
#pragma omp parallel for 
 for(size_t j=0; j<Le; j++){
    for(size_t i=0; i<W; i++){      
      size_t n1 = ( j * W + i ) * 4;

      
      eig_ket.segment(n1,4) =  b_a * eig_p_ket.segment(n1,4);
      eig_ket.segment(n1,4) += H_1 * eig_p_ket.segment(n1,4);
      eig_ket.segment(n1,4) += H_1.adjoint() * eig_p_ket.segment(n1,4);

      
      size_t n2 = (  j * W + ( i + 1 ) % W ) * 4;
      eig_ket.segment(n1,4) +=  H_2  * eig_p_ket.segment(n2,4);
      
      n2 = ( ( ( j + 1 ) % Le ) * W + i ) * 4;
      eig_ket.segment(n1, 4) +=  H_3  * eig_p_ket.segment(n2, 4);
      
      n2 = ( ( ( j + 1 ) % Le ) * W    +    ( ( i - 1 ) == size_t(-1) ? ( W - 1 ) : ( i - 1 ) )  ) * 4;
      eig_ket.segment(n1,4) += H_4 * eig_p_ket.segment(n2,4);
      

      
      //Adjoints      
      n2 = ( j * W + ( ( i - 1 ) == size_t(-1) ? ( W - 1 ) : ( i - 1 ) )  ) * 4;
      eig_ket.segment(n1,4) += H_2.adjoint() * eig_p_ket.segment(n2,4);
      
      n2 = (  ( ( j - 1 ) == size_t(-1) ? ( Le - 1 ) : ( j - 1 ) ) * W + i ) * 4;
      eig_ket.segment(n1, 4) += H_3.adjoint() * eig_p_ket.segment(n2, 4);
      
      n2 = ( ( ( j - 1 ) == size_t(-1) ? ( Le - 1 ) : ( j - 1 ) ) * W +   ( i + 1 ) % W  ) * 4;
      eig_ket.segment(n1,4) += H_4.adjoint() * eig_p_ket.segment(n2,4);
      

      //eig_ket.segment(n1,4) *= dmp_op[n1/4];
    }
 }

 if( this->parameters().dis_str_ != 0.0 ){
  #pragma omp parallel for
  for(size_t i = 0; i < Dim/2; i++){
    eig_ket[2*i]   += disorder_potential[i] * eig_p_ket[2*i] / a;
    eig_ket[2*i+1] += disorder_potential[i] * eig_p_ket[2*i+1] / a;
  }
}

 

 
};



void Graphene_KaneMele::Hr_update_cheb ( type ket[], type p_ket[], type pp_ket[]){
  size_t Le = this->parameters().LE_,
    W  = this->parameters().W_,
    Dim = this->lattice_dim();


  r_type a = this->a(),
         b = this->b();

  r_type b_a = b/a;
  


  Eigen::Matrix4cd
    Id = Eigen::Matrix4d::Identity(), H_1, H_2, H_3, H_4;

  H_1 = H_1_/a;   // the shift b/a is added once, below
  H_2 = H_2_/a;
  H_3 = H_3_/a;
  H_4 = H_4_/a;

  //r_type *dmp_op = damp_op();  
  r_type *disorder_potential = dis();

  
  Eigen::Map<Eigen::VectorXcd> eig_ket(ket,Dim),
    eig_p_ket(p_ket, Dim),
    eig_pp_ket(pp_ket, Dim);



  
#pragma omp parallel for 
 for(size_t j=0; j<Le; j++){
    for(size_t i=0; i<W; i++){      
      size_t n1 = ( j * W + i ) * 4;
      
      eig_ket.segment(n1,4) = b_a  * eig_p_ket.segment(n1,4) - 0.5 */* dmp_op[n1/4] */ eig_pp_ket.segment(n1,4);

      
      eig_ket.segment(n1,4) += H_1 * eig_p_ket.segment(n1,4);
      eig_ket.segment(n1,4) += H_1.adjoint() * eig_p_ket.segment(n1,4);

      
      
      size_t n2 = (  j * W + ( i + 1 ) % W ) * 4;
      eig_ket.segment(n1,4) +=  H_2  * eig_p_ket.segment(n2,4);

      n2 = ( ( ( j + 1 ) % Le ) * W + i ) * 4;
      eig_ket.segment(n1, 4) +=  H_3  * eig_p_ket.segment(n2, 4);

      n2 = ( ( ( j + 1 ) % Le ) * W    +    ( ( i - 1 ) == size_t(-1) ? ( W - 1 ) : ( i - 1 ) )  ) * 4;
      eig_ket.segment(n1,4) += H_4 * eig_p_ket.segment(n2,4);
      



      //Adjoints
      n2 = ( j * W + ( ( i - 1 ) == size_t(-1) ? ( W - 1 ) : ( i - 1 ) )  ) * 4;
      eig_ket.segment(n1,4) += H_2.adjoint() * eig_p_ket.segment(n2,4);

      n2 = (  ( ( j - 1 ) == size_t(-1) ? ( Le - 1 ) : ( j - 1 ) ) * W + i ) * 4;
      eig_ket.segment(n1, 4) += H_3.adjoint() * eig_p_ket.segment(n2, 4);
      
      n2 = ( ( ( j - 1 ) == size_t(-1) ? ( Le - 1 ) : ( j - 1 ) ) * W  +   ( i + 1 ) % W  ) * 4;
      eig_ket.segment(n1,4) += H_4.adjoint() * eig_p_ket.segment(n2,4);


      
      //eig_ket.segment(n1,4) *= 2.0 * dmp_op[n1/4];
      eig_ket.segment(n1,4) *= 2.0;
      
      eig_pp_ket.segment(n1,4) = eig_p_ket.segment(n1,4); 
    }
 }


 
  

 
 if( this->parameters().dis_str_ != 0.0 ){
  #pragma omp parallel for
 for(size_t i = 0; i < Dim/2; i++){
    eig_ket[2*i] += 2.0 * disorder_potential[i] * eig_p_ket[2*i] / a;
    eig_ket[2*i+1] += 2.0 * disorder_potential[i] * eig_p_ket[2*i+1] / a;
 }
 }

   
 
 eig_p_ket = eig_ket;

 
};




void Graphene_KaneMele::update_cheb_filtered ( type ket[], type p_ket[], type pp_ket[], type disp_factor){
  size_t Le = this->parameters().LE_,
    W  = this->parameters().W_,
    Dim = this->lattice_dim();


  r_type a = this->a(),
         b = this->b();

  r_type b_a = b/a;
  
          
  Eigen::Matrix4cd
    Id = Eigen::Matrix4d::Identity(), H_1, H_2, H_3, H_4;

  H_1 = H_1_/a;   // the shift b/a is added once, below
  H_2 = H_2_/a;
  H_3 = H_3_/a;
  H_4 = H_4_/a;

  // r_type *dmp_op = damp_op();  
  r_type * disorder_potential = dis();


  Eigen::Map<Eigen::VectorXcd> eig_ket(ket,Dim),
    eig_p_ket(p_ket, Dim),
    eig_pp_ket(pp_ket, Dim);


#pragma omp parallel for 
 for(size_t j=0; j<Le; j++){
    for(size_t i=0; i<W; i++){      
      size_t n1 = ( j * W + i ) * 4;
      
      eig_ket.segment(n1,4) = b_a  * eig_p_ket.segment(n1,4) - 0.5 * disp_factor */* dmp_op[n1/4] */ eig_pp_ket.segment(n1,4);

      
      eig_ket.segment(n1,4) += H_1 * eig_p_ket.segment(n1,4);
      eig_ket.segment(n1,4) += H_1.adjoint() * eig_p_ket.segment(n1,4);

      
      
      size_t n2 = (  j * W + ( i + 1 ) % W ) * 4;
      eig_ket.segment(n1,4) +=  H_2  * eig_p_ket.segment(n2,4);

      n2 = ( ( ( j + 1 ) % Le ) * W + i ) * 4;
      eig_ket.segment(n1, 4) +=  H_3  * eig_p_ket.segment(n2, 4);

      n2 = ( ( ( j + 1 ) % Le ) * W    +       ( i + 1 ) % W ) * 4;
      eig_ket.segment(n1,4) += H_4 * eig_p_ket.segment(n2,4);
      



      //Adjoints
      n2 = ( j * W + ( ( i - 1 ) == size_t(-1) ? ( W - 1 ) : ( i - 1 ) )  ) * 4;
      eig_ket.segment(n1,4) += H_2.adjoint() * eig_p_ket.segment(n2,4);

      n2 = (  ( ( j - 1 ) == size_t(-1) ? ( Le - 1 ) : ( j - 1 ) ) * W + i ) * 4;
      eig_ket.segment(n1, 4) += H_3.adjoint() * eig_p_ket.segment(n2, 4);
      
      n2 = ( ( ( j - 1 ) == size_t(-1) ? ( Le - 1 ) : ( j - 1 ) ) * W +  ( ( i - 1 ) == size_t(-1) ? ( W - 1 ) : ( i - 1 ) )  ) * 4;
      eig_ket.segment(n1,4) += H_4.adjoint() * eig_p_ket.segment(n2,4);


      
      eig_ket.segment(n1,4) *= 2.0 * disp_factor ;//* dmp_op[n1/4];
      
      eig_pp_ket.segment(n1,4) = eig_p_ket.segment(n1,4); 
    }
 }


 
 if( disorder_potential != NULL )
   for( size_t i = 0; i < 2 * W * Le ; i ++ )
     eig_ket.segment(i,2) += 2.0 */* dmp_op[i] */ disorder_potential[ i ] * eig_p_ket.segment(i,2)/a;

 
 eig_p_ket = eig_ket;
 
};





void Graphene_KaneMele::vel_op_y (type* ket, type* p_ket){

  size_t Le = this->parameters().LE_,
    W  = this->parameters().W_,
    Dim = this->lattice_dim();
  

  Eigen::Matrix4cd H_KM, H_1, H_2, H_3, H_4;

  H_1 = H_1_;
  H_2 = H_2_;
  H_3 = H_3_;
  H_4 = H_4_;


  //  Eigen::Vector3d v1{ this->parameters().W_* 0.5 * sqrt(3.0),   this->parameters().W_* 3.0/2,  0 },
  //  v2{ -this->parameters().LE_* 0.5 * sqrt(3.0),    this->parameters().LE_ * 3.0 /2,  0 };

  
  std::complex<r_type>
    j1(0, 1.0),
    d_y  = j1  * a0_, 
    d_y2 = j1 * sin( M_PI / 6.0 )  * a0_,
    d_y3 = j1 * 3.0 / 2.0  * a0_;


  
  H_1.block(0,2,2,2) *= -d_y;
  H_1.block(2,0,2,2) *= -d_y;
  H_1.block(0,0,2,2) *= 0.0;
  H_1.block(2,2,2,2) *= 0.0;

  
  
  H_2.block(0,0,2,2) *= d_y3;
  H_2.block(2,2,2,2) *= d_y3;
  
  H_3.block(0,0,2,2) *= d_y3;
  H_3.block(2,2,2,2) *= d_y3;


  
  H_2.block(0,2,2,2) *= d_y2;
  H_2.block(2,0,2,2) *= d_y2;
  
  H_3.block(0,2,2,2) *= d_y2;
  H_3.block(2,0,2,2) *= d_y2;

  
  Eigen::Map<Eigen::VectorXcd> eig_ket(ket,Dim),
    eig_p_ket(p_ket, Dim);

    
#pragma omp parallel for 
 for(size_t j=0; j<Le; j++){
    for(size_t i=0; i<W; i++){      
      size_t n1 = ( (j) * W + i ) * 4;

      
      eig_ket.segment(n1,4) = H_1 * eig_p_ket.segment(n1,4);
      eig_ket.segment(n1,4) += H_1.adjoint() * eig_p_ket.segment(n1,4);

      
      size_t n2 = ( ( j ) * W + ( i + 1 ) % W ) * 4;
      //if(i+1<W)
      eig_ket.segment(n1,4) += H_2 * eig_p_ket.segment(n2,4);

      
      n2 = ( ( ( j + 1 ) % Le ) * W + i ) * 4;
      //if(j+1<Le)
      eig_ket.segment(n1, 4) += H_3 * eig_p_ket.segment(n2, 4);


      
      n2 = ( ( j ) * W + ( ( i - 1 ) == size_t(-1) ? (W-1) : (i-1) )  ) * 4;
      //if(i-1>=0)
      eig_ket.segment(n1,4) += H_2.adjoint() * eig_p_ket.segment(n2,4);

      
      n2 = (  ( ( j - 1 ) == size_t(-1) ? (Le - 1) : (j-1) ) * W + i ) * 4;
      //if(j-1>=0)
      eig_ket.segment(n1, 4) +=  H_3.adjoint() * eig_p_ket.segment(n2, 4);
       
    }
 }   


 //eig_ket*=sqrt(3)/3;
 
};



void Graphene_KaneMele::vel_op_x (type* ket, type* p_ket){

  size_t Le = this->parameters().LE_,
    W  = this->parameters().W_,
    Dim = this->lattice_dim();

  
  Eigen::Vector3d
    v1{ this->parameters().W_* 0.5 * sqrt( 3.0 ),   this->parameters().W_* 3.0 / 2.0,  0 },
    v2{ -this->parameters().LE_* 0.5 * sqrt( 3.0 ),    this->parameters().LE_ * 3.0 / 2.0,  0 };

  
  Eigen::Matrix4cd
    H_KM,
    H_1,
    H_2,
    H_3,
    H_4;
  
  H_1 = H_1_;
  H_2 = H_2_;
  H_3 = H_3_;
  H_4 = H_4_;
  
  
  std::complex<r_type>
    j1(0, 1.0),
    d_x  = j1 * cos( M_PI /6.0 ) * a0_,
    d_x2 = j1 * 0.5 * sqrt( 3.0 )  * a0_;


    
  H_2.block(0,0,2,2) *= -d_x2;
  H_2.block(2,2,2,2) *= -d_x2;
  
  H_3.block(0,0,2,2) *= d_x2;
  H_3.block(2,2,2,2) *= d_x2;
  
  H_4.block(0,0,2,2) *= 2.0 * d_x2;
  H_4.block(2,2,2,2) *= 2.0 * d_x2;
  

  
  H_2.block(0,2,2,2) *=  -d_x;
  H_2.block(2,0,2,2) *=  -d_x;
  
  H_3.block(0,2,2,2) *=  d_x;
  H_3.block(2,0,2,2) *=  d_x;

  H_4.block(0,2,2,2) *=  d_x;
  H_4.block(2,0,2,2) *=  d_x;
  

  
  Eigen::Map<Eigen::VectorXcd> eig_ket(ket,Dim),
    eig_p_ket(p_ket, Dim);
  
    
#pragma omp parallel for 
 for(size_t j=0; j<Le; j++){
    for(size_t i=0; i<W; i++){      
      size_t n1 = ( j * W + i ) * 4;

      

      size_t n2 = ( j * W + ( i + 1 ) % W ) * 4;
      eig_ket.segment(n1,4)   =  H_2 * eig_p_ket.segment(n2,4);

      n2 = ( ( ( j + 1 ) % Le ) * W + i ) * 4;
      eig_ket.segment(n1, 4) +=  H_3 * eig_p_ket.segment(n2, 4);

      n2 = ( ( ( j + 1 ) % Le )* W + ( ( i - 1 ) == size_t(-1) ? (W-1) : (i-1) )  ) * 4;
      eig_ket.segment(n1,4)  +=  H_4 * eig_p_ket.segment(n2,4);

      

      //Adjoints
      n2 = ( ( j ) * W + ( ( i - 1 ) == size_t(-1) ? (W-1) : (i-1) )  ) * 4;
      eig_ket.segment( n1, 4 ) +=   H_2.adjoint() * eig_p_ket.segment(n2,4);
      
      n2 = (  ( ( j - 1 ) == size_t(-1) ? (Le - 1) : (j-1) ) * W + i ) * 4;
      eig_ket.segment( n1, 4 ) +=  H_3.adjoint() * eig_p_ket.segment(n2, 4);
	
      n2 = ( ( ( j - 1 ) == size_t(-1) ? (Le-1) : (j-1) ) * W  + ( i + 1 ) % W   ) * 4;
      eig_ket.segment( n1, 4 ) +=  H_4.adjoint() * eig_p_ket.segment(n2,4);

    }
 }

 //eig_ket *= sqrt(3)/3;
 
};





 








// Velocity (or spin) operator applied inside the k-window, whatever k_space_ is set to.
// The velocity is k-diagonal, so it maps the window onto itself.
void Graphene_KaneMele::k_vel_op(type* ket, type* p_ket, int dir){

  if( dir == 0 )
    k_vel_op_x_cut( ket, p_ket );

  if( dir == 1 )
    k_vel_op_y_cut( ket, p_ket );

  if( dir == 2 || dir == 3 || dir == 4 )
    this->J( ket, p_ket, dir - 2, window_dim() );

  if( dir == 5 ){
    std::vector<type> tmp( window_dim() );
    this->J( tmp.data(), p_ket, 2, window_dim() );
    k_vel_op_y_cut( ket, tmp.data() );
  }
}



// Anderson disorder on every atom of the lattice: one value per (cell, sublattice), shared by both spins.
void Graphene_KaneMele::lattice_Anderson_disorder(){

  const size_t num_atoms = lattice_dim() / 2;
  const r_type str = this->parameters().dis_str_;
  r_type* dis_vec  = this->dis();

  for( size_t i = 0; i < num_atoms; i++ )
    dis_vec[i] = str * this->rng().get() - str / 2;
}
