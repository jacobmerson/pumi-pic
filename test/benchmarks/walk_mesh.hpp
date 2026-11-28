struct HostMesh{
 o::HostRead<double> xyz;o::HostRead<int> cells,face_vertices,face_offsets,global_cells;
 std::vector<double> cdf,diameters;Oracle oracle;
 double mean_diameter=0,mean_volume=0,volume_weighted_diameter=0;
 bool uniform_starts=std::getenv("PUMIPIC_WALK_START")&&std::string(std::getenv("PUMIPIC_WALK_START"))=="uniform";
 HostMesh(o::Mesh&m,const std::string&metadata):xyz(m.coords()),cells(m.ask_elem_verts()),face_vertices(m.ask_verts_of(2)),face_offsets(m.ask_up(2,3).a2ab){
  std::ifstream in(metadata);int box;in>>box;oracle.box=box;for(auto&axis:oracle.axes)for(auto&x:axis)in>>x;for(auto&x:oracle.lo)in>>x;for(auto&x:oracle.hi)in>>x;in>>oracle.guard>>oracle.coordinate_scale>>oracle.aspect;if(!in)throw std::runtime_error("invalid reference metadata");
  cdf.resize(m.nelems());diameters.resize(m.nelems());long double total=0;
  for(int e=0;e<m.nelems();++e){V p[4];for(int v=0;v<4;++v)p[v]=vertex(cells[4*e+v]);long double d=determinant(sub(p[1],p[0]),sub(p[2],p[0]),sub(p[3],p[0]));if(!(d>0))throw std::runtime_error("nonpositive mesh orientation");total+=d/6;cdf[e]=double(total);double length=0;for(int a=0;a<4;++a)for(int b=a+1;b<4;++b){auto delta=sub(p[a],p[b]);length=std::max(length,double(std::sqrt(delta[0]*delta[0]+delta[1]*delta[1]+delta[2]*delta[2])));}diameters[e]=length;
  }
  long double sum=0,weighted=0,previous=0;
  for(std::size_t i=0;i<diameters.size();++i){sum+=diameters[i];weighted+=diameters[i]*(static_cast<long double>(cdf[i])-previous);previous=cdf[i];}
  mean_diameter=double(sum/diameters.size());mean_volume=cdf.back()/diameters.size();volume_weighted_diameter=double(weighted/cdf.back());
  std::printf("MFP_MESH {\"elements\":%zu,\"size_definition\":\"arithmetic_mean_maximum_edge\",\"mean_diameter\":%.17g,\"cube_root_mean_volume\":%.17g,\"volume_weighted_diameter\":%.17g}\n",diameters.size(),mean_diameter,std::cbrt(mean_volume),volume_weighted_diameter);std::fflush(stdout);
 }
 V vertex(int v)const{return {xyz[3*v],xyz[3*v+1],xyz[3*v+2]};}
 int seed(int id,bool volume)const{if(!volume)return int(mix(std::uint64_t(id)+17)%cdf.size());double s=uniform(std::uint64_t(id)+17)*cdf.back();return std::min(int(std::upper_bound(cdf.begin(),cdf.end(),s)-cdf.begin()),int(cdf.size()-1));}
 Ray ray(int id,bool volume,double ratio)const{Ray r{};r.seed=seed(id,volume);r.diameter=diameters[r.seed];std::array<double,4>weights{.25,.25,.25,.25};if(uniform_starts){std::array<double,3>cuts;for(int d=0;d<3;++d)cuts[d]=uniform(std::uint64_t(id)*13+912731+d);std::sort(cuts.begin(),cuts.end());weights={cuts[0],cuts[1]-cuts[0],cuts[2]-cuts[1],1-cuts[2]};}for(int v=0;v<4;++v){auto p=vertex(cells[4*r.seed+v]);for(int d=0;d<3;++d)r.a[d]+=p[d]*weights[v];}const double z=2*uniform(std::uint64_t(id)*7+119)-1,phi=6.2831853071795864769*uniform(std::uint64_t(id)*7+120),radial=std::sqrt(std::max(0.,1-z*z));V direction{radial*std::cos(phi),radial*std::sin(phi),z};const double length=-ratio*mean_diameter*std::log(uniform(std::uint64_t(id)+0x71f51d6a8ba974e5ULL));for(int d=0;d<3;++d)r.b[d]=r.a[d]+length*direction[d];return r;}
 double first_exit(const Ray&r)const{double t=1;for(int d=0;d<3;++d){long double a=0,b=0;for(int k=0;k<3;++k){a+=static_cast<long double>(oracle.axes[d][k])*r.a[k];b+=static_cast<long double>(oracle.axes[d][k])*r.b[k];}if(b<oracle.lo[d])t=std::min(t,double((oracle.lo[d]-a)/(b-a)));else if(b>oracle.hi[d])t=std::min(t,double((oracle.hi[d]-a)/(b-a)));}return t;}
 bool contains(int e,const V&x,double tolerance)const{if(e<0||4*e+3>=cells.size())return false;V a=vertex(cells[4*e]);auto u=sub(vertex(cells[4*e+1]),a),v=sub(vertex(cells[4*e+2]),a),w=sub(vertex(cells[4*e+3]),a),q=sub(x,a);long double d=determinant(u,v,w);std::array<long double,4>n{0,determinant(q,v,w),determinant(u,q,w),determinant(u,v,q)};n[0]=d-n[1]-n[2]-n[3];for(auto y:n)if(y < -tolerance*diameters[e]*diameters[e])return false;return true;}
 bool on_face(int f,const V&x,double tolerance)const{
  if(f<0||f+1>=face_offsets.size()||face_offsets[f+1]-face_offsets[f]!=1)return false;
  auto a=vertex(face_vertices[3*f]),b=vertex(face_vertices[3*f+1]),c=vertex(face_vertices[3*f+2]);auto u=sub(b,a),v=sub(c,a),w=sub(x,a);auto dot=[](const LD&a,const LD&b){return a[0]*b[0]+a[1]*b[1]+a[2]*b[2];};LD normal{u[1]*v[2]-u[2]*v[1],u[2]*v[0]-u[0]*v[2],u[0]*v[1]-u[1]*v[0]};long double norm=std::sqrt(dot(normal,normal));if(std::abs(dot(normal,w))>tolerance*norm)return false;
  long double uu=dot(u,u),uv=dot(u,v),vv=dot(v,v),wu=dot(w,u),wv=dot(w,v),den=uu*vv-uv*uv;long double alpha=(wu*vv-wv*uv)/den,beta=(wv*uu-wu*uv)/den;long double band=tolerance*std::sqrt(std::max(uu,vv))/norm;return alpha>=-band&&beta>=-band&&alpha+beta<=1+band;
 }
 void describe(int count,double ratio)const{
  std::vector<double> lengths;lengths.reserve(count);long double sum=0,normalized=0;int in_seed=0;double clipped=0;
  for(int id=0;id<count;++id){const auto r=ray(id,true,ratio);const auto d=sub(r.b,r.a);const double length=std::sqrt(d[0]*d[0]+d[1]*d[1]+d[2]*d[2]);lengths.push_back(length);sum+=length;normalized+=length/r.diameter;in_seed+=contains(r.seed,r.b,0);clipped+=first_exit(r)<1;}
  std::sort(lengths.begin(),lengths.end());
  std::printf("MFP_CORPUS {\"particles\":%d,\"mfp_over_mean_diameter\":%.17g,\"requested_mean_length\":%.17g,\"sample_mean_length\":%.17g,\"median_length\":%.17g,\"p99_length\":%.17g,\"sample_mean_length_over_start_diameter\":%.17g,\"stay_in_start_cell\":%d,\"boundary_truncated\":%.0f,\"directions\":\"isotropic\",\"lengths\":\"exponential\"}\n",count,ratio,ratio*mean_diameter,double(sum/count),lengths[count/2],lengths[std::min(count-1,int(.99*count))],double(normalized/count),in_seed,clipped);std::fflush(stdout);
 }

};
