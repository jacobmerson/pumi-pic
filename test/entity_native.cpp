#include <pumipic_entity_native.hpp>
#ifdef PUMIPIC_TEST_PRECOMPUTED
#include <pumipic_entity_precomputed.hpp>
#endif
#include <Omega_h_build.hpp>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

namespace o=Omega_h;
namespace p=pumipic;
namespace n=p::entity_native;

template<int Dim> struct Recorder {
  std::vector<n::Event<Dim>>* events;
  n::Action operator()(int,const n::Event<Dim>& event,o::Vector<Dim>&)const {
    events->push_back(event);return n::Action::proceed;
  }
};

template<int Dim> struct Reflect {
  std::vector<n::Event<Dim>>* events;
  int* reflections;
  double target_x;
  n::Action operator()(int,const n::Event<Dim>& event,o::Vector<Dim>& destination)const {
    events->push_back(event);
    if(event.exterior){destination=event.end;destination[0]=target_x;++*reflections;}
    return n::Action::proceed;
  }
};

// Independent long-double solve checks the midpoint of every element tally.
template<int Dim> bool contains(const o::HostRead<double>& xyz,
    const o::HostRead<int>& cells,int cell,const o::Vector<Dim>& point) {
  long double a[Dim][Dim+1];
  for(int r=0;r<Dim;++r){
    const long double anchor=xyz[Dim*cells[(Dim+1)*cell]+r];
    for(int c=0;c<Dim;++c)a[r][c]=static_cast<long double>(xyz[Dim*cells[(Dim+1)*cell+c+1]+r])-anchor;
    a[r][Dim]=static_cast<long double>(point[r])-anchor;
  }
  for(int c=0;c<Dim;++c){
    int pivot=c;for(int r=c+1;r<Dim;++r)if(std::abs(a[r][c])>std::abs(a[pivot][c]))pivot=r;
    if(a[pivot][c]==0)return false;
    for(int k=c;k<=Dim;++k)std::swap(a[c][k],a[pivot][k]);
    const auto scale=a[c][c];for(int k=c;k<=Dim;++k)a[c][k]/=scale;
    for(int r=0;r<Dim;++r)if(r!=c){const auto b=a[r][c];for(int k=c;k<=Dim;++k)a[r][k]-=b*a[c][k];}
  }
  long double first=1;
  for(int d=0;d<Dim;++d){if(a[d][Dim]<-1e-10)return false;first-=a[d][Dim];}
  return first>=-1e-10;
}

template<int Dim> int exercise(o::Library& lib,double width=1){
  auto mesh=o::build_box(lib.self(),OMEGA_H_SIMPLEX,1,1,Dim==3?1:0,3,3,Dim==3?3:0);
  if(width!=1){
    const o::HostRead<double> old(mesh.coords());o::HostWrite<double> moved(old.size());
    for(int i=0;i<old.size();++i)moved[i]=old[i]*(i%Dim==0?width:1);
    mesh.set_coords(o::Write<double>(moved));
  }
  std::array<double,Dim> factors;factors.fill(1e-8);
#ifdef PUMIPIC_TEST_PRECOMPUTED
  static_assert(Dim==3,"precomputed geometry currently implements tetrahedra");
  // This fixture's endpoints lie within [-1.25,1.25].
  const auto cache=n::precomputed::prepare(mesh,1.25);
  PS_ALWAYS_ASSERT(cache.valid);
  n::PrecomputedGeometry geometry(mesh,cache);
#else
  n::Geometry<Dim> geometry(mesh,
      p::detail::native_geometry::neighbor_tolerances<Dim>(mesh,factors));
#endif
  const o::HostRead<double> xyz(mesh.coords());const o::HostRead<int> cells(mesh.ask_elem_verts());
  int failures=0,queries=0;
  for(int entity_dim=0;entity_dim<=Dim;++entity_dim){
    const o::HostRead<int> vertices(entity_dim?mesh.ask_verts_of(entity_dim):o::LOs());
    for(int id=0;id<std::min(64,mesh.nents(entity_dim));++id){
      o::Vector<Dim> origin=o::zero_vector<Dim>();
      for(int v=0;v<=entity_dim;++v){
        const int vertex=entity_dim?vertices[(entity_dim+1)*id+v]:id;
        for(int d=0;d<Dim;++d)origin[d]+=xyz[Dim*vertex+d]/(entity_dim+1);
      }
      for(int ray=0;ray<8;++ray){
        n::State<Dim> initial;initial.origin=origin;initial.location={id,entity_dim};
        for(int d=0;d<Dim;++d)
          initial.destination[d]=(-.25+1.5*double((id*37+ray*19+d*53)%127)/126)*(d==0?width:1);
        if(ray==0)initial.destination=origin;
        if(ray==1&&entity_dim==Dim)
          for(int d=0;d<Dim;++d)initial.destination[d]=origin[d]+.0001*(d+1)*(d==0?width:1);
        const auto delta=initial.destination-initial.origin;
        double expected_fraction=1;
        for(int d=0;d<Dim;++d){
          if(initial.destination[d]<0)expected_fraction=std::min(expected_fraction,-origin[d]/delta[d]);
          const double upper=d==0?width:1;
          if(initial.destination[d]>upper)expected_fraction=std::min(expected_fraction,(upper-origin[d])/delta[d]);
        }
        const double expected=o::norm(delta)*expected_fraction;
        std::vector<n::Event<Dim>> events,stepped;
        auto full=initial;const Recorder<Dim> record{&events};n::walk(geometry,full,0,record,4096);
        auto resumed=initial;const Recorder<Dim> step_record{&stepped};
        for(int step=0;step<4096;++step){
          n::walk(geometry,resumed,0,step_record,1);
          if(resumed.status!=n::Status::yielded)break;
        }
        double length=0;bool valid=full.status==n::Status::complete||full.status==n::Status::exited;
        for(const auto& event:events){
          length+=event.length;
          valid&=event.length>=0&&(event.region>=0?
              contains<Dim>(xyz,cells,event.region,(event.begin+event.end)/2.):event.exterior&&event.length==0);
        }
        valid&=std::abs(length-expected)<=1e-10*(1+expected);
        valid&=full.status==resumed.status&&events.size()==stepped.size();
        for(std::size_t i=0;i<events.size()&&i<stepped.size();++i)
          valid&=events[i].region==stepped[i].region&&std::abs(events[i].length-stepped[i].length)<1e-12;
        ++queries;
        if(!valid){
          if(failures<12)std::printf("NATIVE_FAILURE dim=%d entity=(%d,%d) ray=%d status=%d resumed=%d events=%zu/%zu length=%.17g expected=%.17g\n",Dim,id,entity_dim,ray,int(full.status),int(resumed.status),events.size(),stepped.size(),length,expected);
          ++failures;
        }
      }
    }
  }
  // A boundary-born particle heading outwards must receive its BC callback,
  // then continue from the same entity after reflection without placement.
  const o::HostRead<int> boundary_vertices(mesh.ask_verts_of(Dim-1));
  for(int face=0;face<mesh.nents(Dim-1);++face){
    bool on_boundary=true;auto start=o::zero_vector<Dim>();
    for(int v=0;v<Dim;++v){const int vertex=boundary_vertices[Dim*face+v];
      on_boundary&=xyz[Dim*vertex]==0;
      for(int d=0;d<Dim;++d)start[d]+=xyz[Dim*vertex+d]/Dim;
    }
    if(!on_boundary)continue;
    for(int budget:{1,4096}){
      n::State<Dim> state;state.origin=start;state.destination=start;
      state.destination[0]=-.1*width;state.location={face,Dim-1};
      int reflections=0;std::vector<n::Event<Dim>> events;
      const Reflect<Dim> callback{&events,&reflections,.1*width};
      for(int launch=0;launch<4096;++launch){
        n::walk(geometry,state,0,callback,budget);
        if(state.status!=n::Status::yielded)break;
      }
      double length=0;for(const auto& event:events)length+=event.length;
      const bool valid=state.status==n::Status::complete&&reflections==1&&
          std::abs(length-.1*width)<1e-10*(1+width);
      ++queries;if(!valid){++failures;std::printf("NATIVE_REFLECTION_FAILURE dim=%d budget=%d\n",Dim,budget);}
    }
    break;
  }
  std::printf("NATIVE_CHECK dim=%d width=%g queries=%d failures=%d\n",Dim,width,queries,failures);
  return failures;
}

int main(int argc,char** argv){o::Library lib(&argc,&argv);return
#ifdef PUMIPIC_TEST_PRECOMPUTED
    // The original extreme-thin fixture remains in the legacy test below;
    // it lies outside this conservative cache's admitted shape/envelope.
    exercise<3>(lib)+exercise<3>(lib,.1)+exercise<3>(lib,.03)?1:0;}
#else
    exercise<2>(lib)+exercise<3>(lib)+exercise<2>(lib,.001)+exercise<3>(lib,.001)?1:0;}
#endif
