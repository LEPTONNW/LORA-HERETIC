// Native IQ lattice search: one warp per 256 weights.
typedef unsigned char u8;
typedef unsigned short u16;
__device__ __forceinline__ float reduce(float x,int n) {
    for(int d=n/2;d;d/=2)x+=__shfl_xor_sync(0xffffffff,x,d);
    return x;
}
__device__ __forceinline__ float maxwarp(float x) {
    #pragma unroll
    for(int d=16;d;d>>=1)x=fmaxf(x,__shfl_xor_sync(0xffffffff,x,d));
    return x;
}
__device__ __forceinline__ float halfval(float f) {
    unsigned short h;
    asm("cvt.rn.f16.f32 %0, %1;":"=h"(h):"f"(f));
    float v;asm("cvt.f32.f16 %0, %1;":"=f"(v):"h"(h));return v;
}
template<int V> __device__ __forceinline__ void nearest(
 const float *a,const float *imp,const float *grid,const int *lut,float step,
 int& best,int& alt,float& num,float& den, bool second) {
    int k=0;
    #pragma unroll
    for(int i=V-1;i>=0;--i){
        float s=a[i]/step;
        if(V==8)k=k*3+(s>2.0625f)+(s>4.25f);
        else k=k*8+min(7,(int)(s*0.5f));
    }
    float e0=1e30f,e1=1e30f;
    int v0=0,v1=0; float p0=0,q0=0;
    #pragma unroll 2
    for(int j=0;j<(second?24:12);++j) {
        int idx=lut[k*24+j];
        float p=0,q=0;
        #pragma unroll
        for(int i=0;i<V;i++){
            float y=grid[idx*V+i];
            p+=imp[i]*a[i]*y; q+=imp[i]*y*y;
        }
        float err=step*q-2*p;
        if(err<e0){e1=e0;v1=v0;e0=err;v0=idx;p0=p;q0=q;}
        else if(err<e1){e1=err;v1=idx;}
    }
    if(second) {
        #pragma unroll
        for(int i=0;i<V;i++){
            float se=e0+4*imp[i]*a[i]*grid[v0*V+i];
            if(se<e1){e1=se; v1=v0|((1<<i)<<10);}
        }
    }
    best=v0;alt=v1;num=p0;den=q0;
}
template<int V> __device__ void initialize(
const float *w,const float *im,int cols,const float *grid,const int *lut,float *base,float *delta,int *codes,float *sc,u8 *sub,int nblocks){
    const int t=blockIdx.x*blockDim.x+threadIdx.x, b=t/32, lane=t%32;
    if (b>=nblocks)return;
    const int G=V==8?2:4;
    float a[8],h[8],sq=0,ws=0;
    #pragma unroll
    for(int i=0;i<8;i++){
        a[i]=fabsf(w[8*t+i]);h[i]=im[(8*t+i)%cols];
        sq+=a[i]*a[i];ws+=h[i];
    }
    float rms=sqrtf(reduce(sq,G)/(G*8)+1.e-24f);
    float gain=-1.0f, local=0;
    for(int trial=0;trial<5;trial++){
        float step=rms*(V==8?(0.30f+trial*0.070f):(0.115f+trial*0.03125f));
        float p=0,q=0;
        #pragma unroll
        for(int u=0;u<8/V;u++){
            int j,k;float pn,qn;
            nearest<V>(a+u*V,h+u*V,grid,lut,step,j,k,pn,qn,false);
            p+=pn;q+=qn;
        }
        p=reduce(p,G);q=reduce(q,G);
        float v=p*p/q;
        if(v>gain){gain=v;local=p/q;}
    }
    float d=fmaxf(maxwarp(local)/31.f,5.96046448e-8f);
    int nib=min(15,(int)(local/(2*d)));
    float y=2*nib+1;
    int best[8/V],alt[8/V];
    for(int pass=0;pass<2;pass++) {
        float p=0,q=0;
        #pragma unroll
        for(int u=0;u<8/V;u++){
            float pn,qn;
            nearest<V>(a+u*V,h+u*V,grid,lut,y*d,best[u],alt[u],pn,qn,pass==1);
            p+=pn;q+=qn;
        }
        p=reduce(p,G);q=reduce(q,G);
        if(pass==0){nib=min(15,(int)((p/q)/(2*d)));y=2*nib+1;}
        d=fmaxf(reduce(y*p,32)/reduce(y*y*q,32),5.96046448e-8f);
    }
    d=halfval(d);
    if(lane==0)sc[b]=d;
    if(lane%G==0)sub[t/G]=nib;
    #pragma unroll
    for(int u=0;u<8/V;u++){
        int i0=best[u],i1=alt[u];
        int signs=0;
        #pragma unroll
        for(int i=0;i<V;i++){
            const int j=8*t+u*V+i;
            int neg=w[j]<0;
            signs|=neg<<i;
            float val=(neg?-1.f:1.f)*y*d*grid[V*i0+i];
            float altval=((neg^((i1>>(10+i))&1))?-1.f:1.f)*y*d*grid[V*(i1&1023)+i];
            base[j]=val;
            delta[j]=altval-val;
        }
        codes[(t*(8/V)+u)*2]=i0|(signs<<10);
        codes[(t*(8/V)+u)*2+1]=i1^(signs<<10);
    }
}
#define ARGS const float *w,const float *im,int cols,const float *grid,const int *lut,float *base,float *delta,int *codes,float *sc,u8 *sub,int nblocks
extern "C" __global__ void init2(ARGS){initialize<8>(w,im,cols,grid,lut,base,delta,codes,sc,sub,nblocks);}
extern "C" __global__ void init3(ARGS){initialize<4>(w,im,cols,grid,lut,base,delta,codes,sc,sub,nblocks);}

// Two-point Gumbel-Softmax search per lattice code. grad is the sampled X^T X
// part of the reconstruction gradient. Logit step sizes use a diagonal metric.
template<int V> __device__ void update(const float *w,const float *base,const float *delta,
 const float *imp,const float *gradient,const float *u,float *logit,float *prob,float *out,
 int count,int cols,int step,int steps,float temp,float lr){
    int t=blockIdx.x*blockDim.x+threadIdx.x;
    if(t>=count)return;
    float denom=1.e-22f,num=0;
    float p=step==0?0.f:prob[t];
    #pragma unroll
    for(int i=0;i<V;i++){
        int j=V*t+i;
        float d=delta[j],a=imp[j%cols],e=base[j]-w[j];
        denom+=a*d*d;
        if(step==0)num+=-(2*e+d)*a*d;
        else num+=2*d*(0.84f*gradient[j]+0.16f*(e+p*d)*a);
    }
    float logval=step==0?fmaxf(-4.f,fminf(1.f,2.f*num/denom-0.15f)):logit[t];
    if(step>0){
        float g=fmaxf(-2.5f,fminf(2.5f,num/denom));
        logval-=lr*g*(p*(1-p)+0.01f);
    }
    logit[t]=logval;
    if(step<steps){
        float z=fmaxf(1.e-6f,fminf(0.999999f,u[t]));
        float noise=__logf(z/(1.f-z));
        p=1.f/(1.f+__expf(-(logval+0.65f*temp*noise)/temp));
    }else p=logval>0.f?1.f:0.f;
    prob[t]=p;
    #pragma unroll
    for(int i=0;i<V;i++){
        int j=V*t+i;
        out[j]=base[j]+delta[j]*p;
    }
}
#define UARGS const float *w,const float *base,const float *delta,const float *imp,const float *gradient,const float *u,float *logit,float *prob,float *out,int count,int cols,int step,int steps,float temp,float lr
#define UV w,base,delta,imp,gradient,u,logit,prob,out,count,cols,step,steps,temp,lr
extern "C" __global__ void step2(UARGS){update<8>(UV);}
extern "C" __global__ void step3(UARGS){update<4>(UV);}
