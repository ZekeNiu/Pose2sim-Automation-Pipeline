// Optional CPU kernels. All ownership, input validation and fallbacks are in
// lab_kernel.py. No Python API, file I/O, third-party runtime or global state.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

struct V { float x,y,z; };
static_assert(sizeof(V)==3*sizeof(float));
inline V operator+(V a,V b) {return {a.x+b.x,a.y+b.y,a.z+b.z};}
inline V operator-(V a,V b) {return {a.x-b.x,a.y-b.y,a.z-b.z};}
inline V operator*(V a,float b) {return {a.x*b,a.y*b,a.z*b};}
inline V cross(V a,V b) {return {a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x};}
inline float dot(V a,V b) {return a.x*b.x+a.y*b.y+a.z*b.z;}
#define API extern "C" __declspec(dllexport)

// Keep the original CSR traversal and float32 accumulation order. Fixing the
// output width lets the compiler keep a row in registers across all its weights.
template<int Width>
int blend(int n, int columns, int nz, const int* offsets, const int* ids,
          const float* weights, const float* input, float* output) noexcept {
    if (offsets[0] != 0 || offsets[n] != nz) return -2;
    for (int row=0; row<n; ++row, output+=Width) {
        const int start=offsets[row], end=offsets[row+1];
        if (end < start || end > nz) return -2;
        float sum[Width]={};
        for (int i=start; i<end; ++i) {
            if (unsigned(ids[i]) >= unsigned(columns)) return -2;
            const float* src=input+size_t(ids[i])*Width;
            for (int j=0; j<Width; ++j) sum[j]+=weights[i]*src[j];
        }
        std::copy_n(sum,Width,output);
    }
    return 0;
}

API int blend_v1(int n, int columns, int nz, int width, const int* offsets, const int* ids,
                 const float* weights, const float* input, float* output) noexcept {
    if (n<0 || columns<0 || nz<0) return -2;
    if (width==3) return blend<3>(n,columns,nz,offsets,ids,weights,input,output);
    if (width==8) return blend<8>(n,columns,nz,offsets,ids,weights,input,output);
    return -2;
}

// A vector field has one common cell and eight neighbours for all three
// channels. Match ndimage's constant boundary and double interpolation.
API void interpolate_v1(int count, int nx, int ny, int nz, const float* field,
                        const V* coords, V* out) noexcept {
    const size_t sx=size_t(ny)*nz, volume=sx*nx;
    for (int i=0; i<count; ++i) {
        const auto [x,y,z]=coords[i];
        if (!(x>=0 && x<=nx-1 && y>=0 && y<=ny-1 && z>=0 && z<=nz-1)) {
            out[i]={};
            continue;
        }
        const int a=std::min(int(x),nx-2), b=std::min(int(y),ny-2), c=std::min(int(z),nz-2);
        const double u=double(x)-a, v=double(y)-b, w=double(z)-c;
        const float* start=field+a*sx+size_t(b)*nz+c;
        double sums[3]={};
        for (int j=0; j<8; ++j) {
            const float* cell=start+(j&4 ? sx : 0)+(j&2 ? nz : 0)+(j&1);
            const double wx=j&4 ? u : 1-u, wy=j&2 ? v : 1-v, wz=j&1 ? w : 1-w;
            for (int k=0; k<3; ++k) sums[k]+=double(cell[k*volume])*wx*wy*wz;
        }
        out[i]={float(sums[0]),float(sums[1]),float(sums[2])};
    }
}

struct Pair {int a,b;};
struct Range {float lo,hi;};
struct Block {int begin,end,first,last;};

API int envelope_v2(int n, int nf, int ne, int nb, V *p, const int *f, const Pair *edges,
                    const Range *limits, const float *free, const Block *blocks,
                    const double *volumes, float scale, const int *offsets,
                    const int *incident, const float *shortest) noexcept {
    std::vector<V> v;
    std::vector<float> degree;
    std::vector<int> active, changed;
    std::vector<uint8_t> seen, expanded;
    try {v.resize(n); degree.resize(n); active.reserve(ne); changed.reserve(n); seen.resize(ne); expanded.resize(n);}
    catch (...) {return -1;}
    // Match Envelope._limit. Both the residual and the contribution to
    // the normaliser approach zero as a short edge enters the active set.
    auto accumulate = [&](int j) {
        auto [a,b]=edges[j]; auto [lo,hi]=limits[j];
        const V d=p[a]-p[b]; const float r2=dot(d,d);
        if(r2>=lo*lo && r2<=hi*hi) return;
        const float r=std::sqrt(r2), error=std::clamp(r,lo,hi)-r;
        if(!error) return;
        const float w=1.f/lo, weight=w*std::min(1.f,std::abs(error)/(.4f*lo));
        const V push=d*((w*error)/(std::max(r,lo)*(free[a]+free[b]+.035f)));
        if(!degree[a]) {changed.push_back(a); v[a]={};}
        if(!degree[b]) {changed.push_back(b); v[b]={};}
        degree[a]+=weight; degree[b]+=weight;
        v[a]=v[a]+push; v[b]=v[b]-push;
    };
    for(int pass=0;pass<2;pass++) {
        for(int k=0;k<nb;k++) {
            auto [a,b,s,t]=blocks[k];
            if(a<0||b>n||b<=a||s<0||t>nf||t<=s) return -2;
            double volume=0, strength=0;
            for(int i=a;i<b;i++) v[i]={};
            for(int i=s;i<t;i++) {
                int l=f[3*i],m=f[3*i+1],r=f[3*i+2];
                if(l<a||m<a||r<a||l>=b||m>=b||r>=b) return -2;
                V area=cross(p[m]-p[l],p[r]-p[l]);
                volume+=dot(area,p[l]-p[f[3*s]]);
                v[l]=v[l]+area; v[m]=v[m]+area; v[r]=v[r]+area;
            }
            double residual=volumes[k]-volume;
            const double slack=.012*std::abs(volumes[k]);
            if(std::abs(residual)<=slack) continue;
            residual-=std::copysign(slack,residual);
            for(int i=a;i<b;i++) strength+=std::sqrt(dot(v[i],v[i]))*free[i];
            if(strength<1.e-12) continue;
            float h=float(.78*residual/strength), bound=.004f*scale;
            h=h>bound?bound:(h< -bound?-bound:h);
            for(int i=a;i<b;i++) {
                const float len=std::sqrt(dot(v[i],v[i]));
                if(len>1.e-12f) p[i]=p[i]+v[i]*(h*free[i]/len);
            }
        }
        changed.clear(); active.clear();
        for(int j=0;j<ne;j++) {
            auto [a,b]=edges[j];
            if(unsigned(a)>=unsigned(n)||unsigned(b)>=unsigned(n)) return -2;
            accumulate(j);
        }
        for(int iter=0;iter<6 && !changed.empty();iter++) {
            for(int i:changed) {
                const float norm=std::max(degree[i],1.f/shortest[i]);
                const V shift=v[i]*(.85f*free[i]/norm);
                const float length=std::sqrt(dot(shift,shift));
                p[i]=p[i]+shift*std::min(1.f,.65f*shortest[i]/std::max(length,1.e-9f));
                degree[i]=0;
            }
            if(iter==5) break;
            // Expand once at every newly corrected vertex. Re-test all
            // these edges on each iteration, including inactive ones.
            const uint8_t stamp=uint8_t(1+pass);
            for(int i:changed) {
                if(expanded[i]==stamp) continue;
                expanded[i]=stamp;
                if(offsets[i]<0 || offsets[i+1]>2*ne) return -2;
                for(int k=offsets[i];k<offsets[i+1];k++) {
                    const int j=incident[k];
                    if(unsigned(j)>=unsigned(ne)) return -2;
                    if(seen[j]==stamp) continue;
                    seen[j]=stamp;
                    active.push_back(j);
                }
            }
            changed.clear();
            for(int j:active) accumulate(j);
        }
    }
    return 0;
}

API int surface_v1(int n, int nf, const V *p, V *normal, const int *faces) noexcept {
    std::vector<V> sums;
    try { sums.resize(n); } catch (...) {return -1;}
    for(int i=0;i<nf;i++,faces+=3) {
        const int a=faces[0], b=faces[1], c=faces[2];
        if(unsigned(a)>=unsigned(n)||unsigned(b)>=unsigned(n)||unsigned(c)>=unsigned(n)) return -2;
        const V area=cross(p[b]-p[a],p[c]-p[a]);
        sums[a]=sums[a]+area; sums[b]=sums[b]+area; sums[c]=sums[c]+area;
    }
    for(int i=0;i<n;i++) {
        const V v=sums[i];
        const float q=dot(v,v);
        if(q>1.e-24f) normal[i]=v*(1.f/std::sqrt(q));
    }
    return 0;
}

API void pose_v1(int n,const float* q,const V* x,const V* normals,V* p,V* dirs) noexcept {
    for(int i=0;i<n;i++,q+=8) {
        const V r{q[0],q[1],q[2]}, t{q[4],q[5],q[6]};
        const float w=q[3], d=q[7], mag=dot(r,r)+w*w;
        const float s=2.f/(mag>1.e-8f?mag:1.e-8f);
        auto rotate=[&](V v) {return v+cross(r,(v*w+cross(r,v)))*s;};
        p[i]=rotate(x[i])+(t*w-r*d+cross(r,t))*s;
        dirs[i]=rotate(normals[i]);
    }
}
