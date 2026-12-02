#include<random>
#include<complex>
#include"static_vars.hpp"
#include"vec_base.hpp"

#include<fstream>
#include<iostream>

void generate_vec(int C, int W, int LE, type rand_vec[], int seed, int r){

  int DIM = (2*C+LE)*W, SUBDIM = LE*W;
  
  std::mt19937 gen;
  gen.seed(seed+r);
  std::uniform_int_distribution<> dis(0, SUBDIM);
  int random_site=dis(gen);

  for(size_t m=0; m < DIM; m++)
    rand_vec[m] = 0;
  
  rand_vec[random_site+C*W] = DIM * 1.0;
  
}



void generate_vec_im(int C, int W, int LE, std::complex<r_type> rand_vec[], int seed, int r){

  int DIM = (2*C+LE)*W, SUBDIM = LE*W;
  
  std::mt19937 gen;
  gen.seed(seed+r);
  std::uniform_int_distribution<> dis(0, SUBDIM);

  for(size_t m=0; m < DIM; m++)
    rand_vec[m] = 0;



  for( int j=C*W; j<C*W+SUBDIM; j++ ){
    double    phase = 2.0 * M_PI * double(dis(gen)) / SUBDIM;
    rand_vec[j] = std::polar(1.0,phase);///sqrt(double(SUBDIM));
  }
}






void Complex_Phase_real::generate_vec_im( std::complex<r_type> rand_vec[], int ){

  const size_t SUBDIM = this->parameters().SUBDIM_;


  for( size_t j = 0; j <  SUBDIM; j++ )
    rand_vec [j] = (2.0*this->rng().get() - 1.)*sqrt(3.0);/// sqrt(double(SUBDIM));   
  
}


void Complex_Phase_real::generate_vec_re( r_type rand_vec[], int ){

  const size_t SUBDIM = this->parameters().SUBDIM_;


  for( size_t j = 0; j <  SUBDIM; j++ )
    rand_vec [j] = (2.0*this->rng().get() - 1.)*sqrt(3.0); /// sqrt(double(SUBDIM));   
  
}





void Complex_Phase::generate_vec_im( std::complex<r_type> rand_vec[], int ){

  const size_t SUBDIM = this->parameters().SUBDIM_;


  for( size_t j = 0; j <  SUBDIM; j++ ){
    double phase = 2.0 * M_PI * this->rng().get() ;
    rand_vec [j] = std::polar( 1.0, phase );// / sqrt(double(SUBDIM));
  }
  
}

void Complex_Phase::generate_vec_re( r_type rand_vec[], int ){

  const size_t SUBDIM = this->parameters().SUBDIM_;

  
  for( size_t j = 0; j <  SUBDIM; j++ )
    rand_vec [j] = (2.0*this->rng().get() - 1.)*sqrt(3.0);/// sqrt(double(SUBDIM));   
  
}








void Direct::generate_vec_im( std::complex<r_type> rand_vec[], int ){

  const size_t DIM = this->parameters().DIM_,
    SUBDIM = this->parameters().SUBDIM_;


#pragma omp parallel for
  for(size_t m=0; m < DIM; m++)
    rand_vec[m] = 0;

  size_t random_site = SUBDIM * this->rng().get();
  
  rand_vec[random_site] = SUBDIM * 1.0;
  
}



void Direct::generate_vec_re( r_type rand_vec[], int ){

  const size_t DIM    = this->parameters().DIM_,
    SUBDIM = this->parameters().SUBDIM_    ;


#pragma omp parallel for
  for(size_t m=0; m < DIM; m++)
    rand_vec[m] = 0;

  size_t random_site = SUBDIM * this->rng().get();
  
  rand_vec[random_site] = SUBDIM * 1.0;
  
}






void FullTrace::generate_vec_im( std::complex<r_type> rand_vec[], int r){

  const size_t DIM = this->parameters().DIM_,
    SUBDIM = this->parameters().SUBDIM_    ;
  
#pragma omp parallel for
  for(size_t m=0; m < DIM; m++)
    rand_vec[m] = 0;


  rand_vec[r+SUBDIM/2] = SUBDIM * 1.0;
  
}



void FullTrace::generate_vec_re( r_type rand_vec[], int r){

  const size_t DIM = this->parameters().DIM_,
    SUBDIM = this->parameters().SUBDIM_    ;


  
#pragma omp parallel for
  for(size_t m=0; m < DIM; m++)
    rand_vec[m] = 0;


  rand_vec[r] = SUBDIM * 1.0;
  
}





void projected_FullTrace::generate_vec_im( std::complex<r_type> rand_vec[], int r){

  size_t SUBDIM = this->parameters().SUBDIM_;


  for( size_t j = 0; j <  SUBDIM; j++ ){
    rand_vec [j] = 0;
    if( ( j - ( r - 1 ) ) % stride_ == 0){
      double phase = 2.0 * M_PI * this->rng().get() ;
      rand_vec [j] = std::polar( 1.0, phase ) / sqrt(double(1.0/stride_));
    }

  }
  
}

void projected_FullTrace::generate_vec_re( r_type rand_vec[], int r){

  size_t SUBDIM = this->parameters().SUBDIM_;

  
  for( size_t j = 0; j <  SUBDIM; j++ )
    if( ( j - ( r - 1 ) ) % stride_ == 0)
      rand_vec [j] = (2.0*this->rng().get() - 1.)*sqrt(3.0)/ sqrt(double(1.0/stride_));   
   
}














void draw_random_vector( Vec_Base& base, Device& device, std::complex<r_type>* rand_vec, int r ){

  device_vars& p = device.parameters();
  const size_t dim = device.rand_vec_dim();

  if( dim == p.DIM_ ){
    base.generate_vec_im( rand_vec, r );
    return;
  }

  // The generators size the vector from DIM_/SUBDIM_ of these same device_vars.
  const size_t old_dim = p.DIM_, old_subdim = p.SUBDIM_;
  p.DIM_ = p.SUBDIM_ = dim;
  base.generate_vec_im( rand_vec, r );
  p.DIM_    = old_dim;
  p.SUBDIM_ = old_subdim;
}
