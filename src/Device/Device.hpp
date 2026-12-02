#ifndef DEVICE_HPP
#define DEVICE_HPP

#include "../static_vars.hpp"
#include "../CAP.hpp"
#include "../Random.hpp"
#include <iostream>
#include <memory>


struct device_vars{
  size_t W_, LE_, C_, DIM_, SUBDIM_,  DIS_DIM_, dis_seed_, projector_option_;
  r_type dis_str_, theta_, d_min_, Bz_;

  r_type DOS_corr_=1.0;
  std::string run_dir_, filename_;
};


class Device{
private:
  device_vars device_vars_;
  Random rng_;

  r_type sysLength_;
  r_type sysSubLength_;

  // Storage owned by the device, freed automatically.
  std::unique_ptr<r_type[]> own_dis_, own_damp_;
  size_t dis_size_ = 0, damp_size_ = 0;

  // Arrays currently in use. They point either to the owned storage above or to arrays
  // passed in through set_dis()/set_damp_op() (e.g. by the solvers), which the device does not own.
  r_type *dis_, *damp_;

public:
  virtual ~Device() = default;

  // The device holds pointers into its own storage, so copying it would leave them dangling.
  Device( const Device& ) = delete;
  Device& operator=( const Device& ) = delete;

  // Default sizes: 4*DIM disorder values (the 4 is a hack to make it work with the RashbaSOC!!)
  // and DIM damping values.
  Device( device_vars& device_vars ) : Device( device_vars, 4 * device_vars.DIM_, device_vars.DIM_ ) {};

  // Devices that know what they need choose the sizes; damp_size = 0 allocates no damping array.
  Device( device_vars& device_vars, size_t dis_size, size_t damp_size ) :
    device_vars_( device_vars ), rng_( device_vars.dis_seed_ ), dis_( nullptr ), damp_( nullptr ){

    dis_size_  = dis_size;
    damp_size_ = damp_size;

    if( dis_size_ > 0 ){
      own_dis_.reset( new r_type[ dis_size_ ] );
      dis_ = own_dis_.get();
      #pragma omp parallel for
      for(size_t i=0; i<dis_size_; i++)
        dis_[i] = 0.0;
    }

    std::cout<< "Heres the damp op dim:  "<<damp_size_<<std::endl;
    if( damp_size_ > 0 ){
      own_damp_.reset( new r_type[ damp_size_ ] );
      damp_ = own_damp_.get();
      #pragma omp parallel for
      for(size_t i=0; i<damp_size_; i++)
        damp_[i] = 1.0;
    }
  };

  // Bytes held by the device besides its Hamiltonian/operators (see Hamiltonian_size()):
  // disorder and damping arrays, plus device-specific work arrays. Used in memory estimates.
  virtual r_type buffers_size(){ return r_type( dis_size_ + damp_size_ ) * sizeof(r_type); };


  virtual int unit_cell_size(){return 1;};

  // Number of entries the random vector is drawn on (see draw_random_vector). A device whose
  // solver vectors live in a subspace of a larger lattice returns the lattice size, and maps the
  // vector to its own basis in rearrange_initial_vec.
  virtual size_t rand_vec_dim(){ return device_vars_.DIM_; };
  void set_sysLength(r_type sysLength){sysLength_=sysLength;};
  r_type sysLength(){return sysLength_;};
  void set_sysSubLength(r_type sysSubLength){sysSubLength_=sysSubLength;};
  r_type sysSubLength(){return sysSubLength_;};

  void set_dis(r_type* new_dis){ dis_=new_dis; };
  void set_damp_op(r_type* new_damp){ damp_ = new_damp; };

  r_type* dis(){ return dis_; };
  r_type* damp_op(){ return damp_; };
  virtual void projector(type*){};
  virtual bool isKspace(){ return false; };
  virtual void Uk_ket(  type*, type*){};
  virtual void to_kSpace(type* , const type*, int ){};
  
  virtual r_type Hamiltonian_size() = 0;  

  virtual void build_Hamiltonian() = 0;
  virtual void damp   ( r_type* ) = 0;
  virtual void update_dis( r_type* ){};
  virtual void update_dis( r_type*, r_type* ){}; 
  virtual void adimensionalize ( r_type,  r_type ) = 0;
  
  virtual void rearrange_initial_vec(type*); //very hacky
  virtual void traceover(type*, type*, int, int) ;
  
  Random& rng(){return rng_;};
  //  CAP& cap(){return cap_;};
  device_vars& parameters(){return device_vars_; };


  virtual void update_cheb_filtered ( type*, type*, type*, r_type*, r_type* , type) {};  

  virtual void update_cheb ( type*, type*, type* ){};  
  virtual void update_cheb ( type*, type*, type*, r_type*, r_type* ) = 0;  
  virtual void update_cheb ( type*, type*, type*, r_type*, r_type , r_type ){};
  virtual void update_cheb ( int ,  int, type*, type*, type*, type*, r_type*, r_type , r_type ){};

  virtual void H_ket ( type*, type*) = 0;
  virtual void H_ket ( type*, type*, r_type*, r_type*) = 0;  

  virtual void vel_op (type*, type*){};
  virtual void vel_op (type*, type*, int){};
  virtual void J (type*, type*, int){};

  
  virtual void setup_velOp() = 0;
  
  void Anderson_disorder();
  void Anderson_disorder( r_type* );  

  void minMax_EigenValues( int , r_type& , r_type& );
};



#endif //DEVICE_HPP
