#include <vector>
#include"Device.hpp"
#include<eigen3/Eigen/Core>
#include<eigen3/Eigen/SparseCore>
#include<chrono>
#include<iostream>
#include<fstream>


void Device::Anderson_disorder(r_type disorder_vec[]){

  size_t SUBDIM = device_vars_.SUBDIM_;
  r_type str = device_vars_.dis_str_;
  
  
  for(size_t i=0;i<SUBDIM; i++){
    r_type random_potential = str * this->rng().get()-str/2;

    
    disorder_vec[i] = random_potential;
  }
  
}




void Device::Anderson_disorder(){

  size_t SUBDIM = device_vars_.SUBDIM_;
  r_type str = device_vars_.dis_str_;
  

        

  for(size_t i=0;i<SUBDIM; i++){
    r_type random_potential = str * this->rng().get()-str/2;
    
    dis_[i] = random_potential;
  }


  


  
}

void Device::rearrange_initial_vec(type r_vec[]){ //supe duper hacky; Standard for 2-terminal devices.
  size_t Dim = this->parameters().DIM_,
    subDim = this->parameters().SUBDIM_;

  size_t C   = this->parameters().C_,
      Le  = this->parameters().LE_,
      W   = this->parameters().W_;

  type tmp[subDim];

  
#pragma omp parallel for
    for(size_t n=0;n<subDim;n++)
      tmp[n]=r_vec[n];

#pragma omp parallel for
    for(size_t n=0;n<Dim;n++)
      r_vec[n] = 0;
        

#pragma omp parallel for
    for(size_t n=0;n<Le*W;n++)
      r_vec[C*W + n ]=tmp[ n];

}

void Device::traceover(type* traced, type* full_vec, int s, int num_reps){ //standard for 2-terminal devices.
  size_t subDim = this->parameters().SUBDIM_,
      C   = this->parameters().C_,
      W   = this->parameters().W_,
      sec_size = subDim/num_reps,
      buffer_length = sec_size;
	
  if( s == num_reps-1 )
      buffer_length += subDim % num_reps;

      
#pragma omp parallel for 
      for(size_t i=0;i<buffer_length;i++)
        traced[i] = full_vec[s*sec_size + i+C*W];

  };



void Device::minMax_EigenValues( int maxIter, r_type& eEmax, r_type& eEmin){ //Power Method; valid if eigenvalues are real
  const Eigen::Index DIM = device_vars_.DIM_;   // lattice-sized: can exceed the int range

  Eigen::Matrix<type, -1, 1> y = Eigen::Matrix<type, -1, 1>::Constant(DIM,1, 1.0/sqrt(double(DIM)) ),
            y_Ant=y;

  // Run the power method without disorder or damping. The arrays in use are restored at the end,
  // so the device is not left pointing at these temporaries.
  r_type *prev_dis = dis_, *prev_damp = damp_;
  std::vector<r_type> filler_vec( DIM, 0.0 ), filler_vec_2( DIM, 1.0 );

  set_dis(filler_vec.data());
  set_damp_op(filler_vec_2.data());

  r_type y_norm = 0;
  r_type Emax, Emin, Emax_2, Emin_2;

  std::cout<<"   Calculating Energy band bounds:    "<<std::endl;
  auto start = std::chrono::steady_clock::now();

  
  for( int i=0; i<maxIter; i++){

    
    this->H_ket(y.data(),y_Ant.data());
    //this->H_ket(y.data(),y_Ant.data(), filler_vec_2, filler_vec);
    y_norm=y.norm();

    
    //Emin_2 = std::real(y_Ant.dot(y)/y_Ant.squaredNorm());
    //std::cout<< Emin_2 <<std::endl;

    
    y=y/y_norm;    
    y_Ant = y;
  }

  

  this->H_ket(y.data(),y_Ant.data());
  //this->H_ket(y.data(),y_Ant.data(), filler_vec_2, filler_vec);
    
  Emax = std::real(y_Ant.dot(y)/y_Ant.squaredNorm());



  
  y  =  Eigen::Matrix<type, -1, 1>::Constant(DIM,1, 1.0/sqrt(DIM) );

  this->adimensionalize(1.0,-Emax);
  
  for( int i=0; i<maxIter; i++){
    this->H_ket(y.data(),y_Ant.data());
    //this->H_ket(y.data(),y_Ant.data(), filler_vec_2, filler_vec);  
    y_norm=y.norm();


    //Emax_2 = std::real(y_Ant.dot(y)/y_Ant.squaredNorm());
    //std::cout<< Emax_2+Emin_2 <<std::endl;

    
    y=y/y_norm;
    y_Ant=y;  


  
  }



  this->H_ket(y.data(),y_Ant.data());
  //this->H_ket(y.data(),y_Ant.data(), filler_vec_2, filler_vec);  

  Emin  = std::real(((y_Ant.dot(y))/y_Ant.squaredNorm()));
  Emin += Emax;

  this->adimensionalize(1.0,Emax);

  set_dis(prev_dis);
  set_damp_op(prev_damp);
   
  auto end = std::chrono::steady_clock::now();
  std::cout<<"   Time to perform Lanczos Recursion:    ";
  int millisec0=std::chrono::duration_cast<std::chrono::milliseconds>
                (end - start).count();
  int sec0=millisec0/1000, min0=sec0/60, reSec0=sec0%60;
  std::cout<<min0<<" min, "<<reSec0<<" secs;"<<
	     " ("<< millisec0<<"ms) "<<std::endl<<std::endl;     


  
  eEmin  = std::min(Emax,Emin);
  eEmax  = std::max(Emax,Emin);
  
    
  std::cout<<"    Highest absolute energy bound:    "<<eEmax<<std::endl;
  std::cout<<"    Lower absolute energy bound:      "<<eEmin<<std::endl<<std::endl<<std::endl;
}
