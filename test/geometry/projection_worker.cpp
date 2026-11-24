#include <pumipic_adjacency.hpp>
#include <Omega_h_library.hpp>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
std::string word(double x){std::uint64_t bits;std::memcpy(&bits,&x,sizeof(bits));std::ostringstream out;out<<'"'<<std::hex<<std::setfill('0')<<std::setw(16)<<bits<<'"';return out.str();}
int main(int argc,char** argv){
  Omega_h::Library library(&argc,&argv);if(argc!=2)return 2;
  std::ifstream in(argv[1]);std::string magic;int dim,count;in>>magic>>dim>>count;
  if(magic!="PUMIPIC_BOUNDED_V1"||(dim!=2&&dim!=3)||count<1)return 2;
  Omega_h::HostWrite<double> input(12*count);
  for(int i=0;i<count;++i){
    int kind,expected;in>>kind>>expected;
    for(int p=0;p<4;++p)for(int d=0;d<3;++d){double x=0;if(d<dim)in>>x;input[12*i+3*p+d]=x;}
    double tau;in>>tau;
  }
  if(!in)return 2;
  const Omega_h::Reals data=Omega_h::Write<double>(input);Omega_h::Write<double> result(3*count);
  Omega_h::parallel_for(count,OMEGA_H_LAMBDA(int i){
    Omega_h::Vector<3> x;Omega_h::Few<Omega_h::Vector<3>,3> triangle;
    for(int d=0;d<3;++d){x[d]=data[12*i+d];for(int v=0;v<3;++v)triangle[v][d]=data[12*i+3*(v+1)+d];}
    const auto q=pumipic::closest_point_on_triangle(triangle,x);
    for(int d=0;d<3;++d)result[3*i+d]=q[d];
  },"public_closest_point_cases");
  const Omega_h::HostRead<double> output(result);
  for(int i=0;i<count;++i){std::cout<<"PROJECTION_REPLY {\"case\":"<<i<<",\"point\":[";for(int d=0;d<dim;++d){if(d)std::cout<<',';std::cout<<word(output[3*i+d]);}std::cout<<"]}\n";}
}
