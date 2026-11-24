#include "particle_backend.hpp"
#include "../search_member_readback.hpp"
#include <Omega_h_build.hpp>
#include <Omega_h_file.hpp>
#include <pumipic_adjacency.hpp>
#include <team_policy.hpp>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <vector>

namespace o=Omega_h;
namespace p=pumipic;
using Particle=p::SearchMembers<p::MemberTypes<p::Vector3d,p::Vector3d,int>>;
using PS=p::ParticleStructure<Particle>;

double read_real(std::istream& in){
  std::string word;if(!(in>>word))throw std::runtime_error("missing binary64 input");
  const auto bits=std::stoull(word,nullptr,16);double x;std::memcpy(&x,&bits,sizeof(x));return x;
}
std::string word(double x){
  std::uint64_t bits;std::memcpy(&bits,&x,sizeof(bits));
  std::ostringstream out;out<<'"'<<std::hex<<std::setfill('0')<<std::setw(16)<<bits<<'"';return out.str();
}
void point(std::ostream& out,const o::HostRead<double>& xyz,int dim,int vertex){
  out<<'[';for(int d=0;d<dim;++d){if(d)out<<',';out<<word(xyz[dim*vertex+d]);}out<<']';
}
// Seed selection is a test-only pivoted long-double solve, independent of
// production cached maps and intersection predicates. Exact checks live in Python.
bool contains(const o::HostRead<int>& cells,const o::HostRead<double>& xyz,
    int dim,int cell,const std::vector<double>& x){
  long double a[3][4]{};
  for(int r=0;r<dim;++r){
    const long double anchor=xyz[dim*cells[(dim+1)*cell]+r];
    for(int c=0;c<dim;++c)a[r][c]=static_cast<long double>(xyz[dim*cells[(dim+1)*cell+c+1]+r])-anchor;
    a[r][dim]=static_cast<long double>(x[r])-anchor;
  }
  for(int c=0;c<dim;++c){
    int pivot=c;for(int r=c+1;r<dim;++r)if(std::abs(a[r][c])>std::abs(a[pivot][c]))pivot=r;
    if(a[pivot][c]==0)return false;
    for(int k=c;k<=dim;++k)std::swap(a[c][k],a[pivot][k]);
    const auto denominator=a[c][c];for(int k=c;k<=dim;++k)a[c][k]/=denominator;
    for(int r=0;r<dim;++r)if(r!=c){const auto b=a[r][c];for(int k=c;k<=dim;++k)a[r][k]-=b*a[c][k];}
  }
  long double first=1;for(int c=0;c<dim;++c){if(a[c][dim]<0)return false;first-=a[c][dim];}
  return first>=0;
}

void export_mesh(o::Mesh& mesh,unsigned request){
  const int dim=mesh.dim();const o::HostRead<double> xyz(mesh.coords());const o::HostRead<int> cells(mesh.ask_elem_verts());
  std::cout<<"GEOMETRY_REPLY {\"request\":"<<request<<",\"ok\":true,\"dim\":"<<dim<<",\"vertices\":[";
  for(int v=0;v<mesh.nverts();++v){if(v)std::cout<<',';point(std::cout,xyz,dim,v);}
  std::cout<<"],\"cells\":[";
  for(int cell=0;cell<mesh.nelems();++cell){if(cell)std::cout<<',';std::cout<<'[';for(int v=0;v<=dim;++v){if(v)std::cout<<',';std::cout<<cells[(dim+1)*cell+v];}std::cout<<']';}
  std::cout<<"]}"<<std::endl;
}
void trace(o::Mesh& mesh,unsigned request,std::istream& in,const std::string& backend){
  const int dim=mesh.dim(),ne=mesh.nelems();int requested,record;
  if(!(in>>requested>>record))throw std::runtime_error("missing query header");
  std::vector<double> a(dim),b(dim);for(auto& x:a)x=read_real(in);for(auto& x:b)x=read_real(in);
  const o::HostRead<double> xyz(mesh.coords());const o::HostRead<int> cells(mesh.ask_elem_verts());
  int seed=requested;
  if(seed<0)for(int cell=0;cell<ne;++cell)if(contains(cells,xyz,dim,cell,a)){seed=cell;break;}
  if(seed<0||seed>=ne)throw std::runtime_error("origin has no valid starting element");
  PS::kkLidView ppe("geometry/ppe",ne);PS::kkGidView gids("geometry/gids",ne);
  o::parallel_for(ne,OMEGA_H_LAMBDA(int cell){ppe(cell)=cell==seed?1:0;gids(cell)=cell;});
  auto policy=p::TeamPolicyAuto(ne,32);
  auto particles=p::testing::make_particles<Particle>(backend,policy,ne,1,ppe,gids);
  auto origin=particles->get<0>(),target=particles->get<1>();auto ids=particles->get<2>();
  o::HostWrite<double> ha(3),hb(3);for(int d=0;d<3;++d){ha[d]=d<dim?a[d]:0.;hb[d]=d<dim?b[d]:0.;}
  const o::Reals da=o::Write<double>(ha),db=o::Write<double>(hb);
  o::Write<int> slot(1,-1);
  auto initialize=PS_LAMBDA(int,int pid,bool mask){if(mask){slot[0]=pid;ids(pid)=20359;for(int d=0;d<3;++d){origin(pid,d)=da[d];target(pid,d)=db[d];}}};
  p::parallel_for(particles.get(),initialize,"geometry_initialize");
  const int native=o::HostRead<int>(slot)[0];if(native<0)throw std::runtime_error("particle allocation failed");
  p::SearchInteger<Particle> parents,faces;p::SearchPoint<Particle> points;
  // This is the public master API. No experimental walker or private predicate.
  const bool found=p::search_mesh(mesh,particles.get(),origin,target,ids,parents,bool(record),faces,points,384,0);
  o::Write<double> after(6);o::Write<int> active(1,0);
  auto gather=PS_LAMBDA(int,int pid,bool mask){if(mask){Kokkos::atomic_inc(&active[0]);for(int d=0;d<3;++d){after[d]=origin(pid,d);after[3+d]=target(pid,d);}}};
  p::parallel_for(particles.get(),gather,"geometry_export");
  const o::HostRead<double> positions(after);const auto hp=search_field_host(parents),hf=search_field_host(faces);
  const int parent=native<hp.size()?hp[native]:-2,face=native<hf.size()?hf[native]:-1;
  std::cout<<"GEOMETRY_REPLY {\"request\":"<<request<<",\"ok\":true,\"found\":"<<(found?"true":"false")
    <<",\"active\":"<<o::HostRead<int>(active)[0]<<",\"seed\":"<<seed<<",\"parent\":"<<parent<<",\"face\":"<<face<<",\"origin_after\":[";
  for(int d=0;d<dim;++d){if(d)std::cout<<',';std::cout<<word(positions[d]);}
  std::cout<<"],\"target_after\":[";for(int d=0;d<dim;++d){if(d)std::cout<<',';std::cout<<word(positions[3+d]);}
  std::cout<<"],\"point\":[";if(points.isAllocated()&&native<points.size()){const auto hx=search_field_host(points,dim);for(int d=0;d<dim;++d){if(d)std::cout<<',';std::cout<<word(hx[dim*native+d]);}}
  std::cout<<"],\"parent_vertices\":[";if(parent>=0&&parent<ne){for(int v=0;v<=dim;++v){if(v)std::cout<<',';point(std::cout,xyz,dim,cells[(dim+1)*parent+v]);}}
  std::cout<<"],\"face_vertices\":[";if(face>=0&&face<mesh.nents(dim-1)){const o::HostRead<int> verts(mesh.ask_verts_of(dim-1));for(int v=0;v<dim;++v){if(v)std::cout<<',';point(std::cout,xyz,dim,verts[dim*face+v]);}}
  std::cout<<"]}"<<std::endl;
}
int main(int argc,char** argv){
  o::Library library(&argc,&argv);const std::string backend=argc>1?argv[1]:"csr";
  if(!p::testing::valid_backend(backend)||library.world()->size()!=1)return 2;
  std::unique_ptr<o::Mesh> mesh;std::string line;
  while(std::getline(std::cin,line)){
    std::istringstream in(line);char operation;unsigned request=0;
    try{
      if(!(in>>operation>>request))throw std::runtime_error("invalid request");
      if(operation=='F'){
        std::string file;in>>std::quoted(file);mesh.reset(new o::Mesh(o::read_mesh_file(file,library.self())));export_mesh(*mesh,request);
      }else if(operation=='B'){
        int dim,n;in>>dim>>n;if((dim!=2&&dim!=3)||n<1||n>512)throw std::runtime_error("invalid box");
        mesh.reset(new o::Mesh(o::build_box(library.self(),OMEGA_H_SIMPLEX,1,1,dim==3?1:0,n,n,dim==3?n:0)));
        std::vector<double> matrix(dim*dim),offset(dim);for(auto& x:matrix)x=read_real(in);for(auto& x:offset)x=read_real(in);
        const o::HostRead<double> old(mesh->coords());o::HostWrite<double> moved(old.size());
        for(int v=0;v<mesh->nverts();++v)for(int d=0;d<dim;++d){double x=offset[d];for(int k=0;k<dim;++k)x+=matrix[dim*d+k]*old[dim*v+k];moved[dim*v+d]=x;}
        mesh->set_coords(o::Write<double>(moved));export_mesh(*mesh,request);
      }else if(operation=='M'){
        int dim,nv,nc;in>>dim>>nv>>nc;if((dim!=2&&dim!=3)||nv<dim+1||nc<1)throw std::runtime_error("invalid simplex mesh");
        o::HostWrite<double> coordinates(dim*nv);o::HostWrite<int> cells((dim+1)*nc);
        for(int i=0;i<coordinates.size();++i)coordinates[i]=read_real(in);for(int i=0;i<cells.size();++i)in>>cells[i];
        mesh.reset(new o::Mesh(&library));mesh->set_comm(library.self());
        o::build_from_elems_and_coords(mesh.get(),OMEGA_H_SIMPLEX,dim,o::Write<int>(cells),o::Write<double>(coordinates));export_mesh(*mesh,request);
      }else if(operation=='Q'&&mesh)trace(*mesh,request,in,backend);
      else throw std::runtime_error("mesh must be loaded before query");
    }catch(const std::exception& error){std::cout<<"GEOMETRY_REPLY {\"request\":"<<request<<",\"ok\":false,\"error\":"<<std::quoted(error.what())<<"}"<<std::endl;}
  }
}
