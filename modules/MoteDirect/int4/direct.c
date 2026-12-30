// Direct read-only group16 INT4 GEMV. No full-size dequant scratch.
#include <stdint.h>
#include <stddef.h>
#include <math.h>
#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#define X86 1
#endif

int direct_avx2(void) {
#if defined(X86) && defined(__GNUC__)
    __builtin_cpu_init();
    return !!__builtin_cpu_supports("avx2");
#else
    return 0;
#endif
}
static float scalar_row(const uint8_t *c, const float *s,const float *x,size_t n) {
    float a=0;
    for(size_t g=0;g<n/16;g++) {
        const float sc=s[g]; const uint8_t *p=c+8*g;
        for(size_t j=0;j<8;j++){
            float w0=((float)(p[j]&15)-7.f)*sc;
            float w1=((float)(p[j]>>4)-7.f)*sc;
            a += w0*x[16*g+2*j]; a += w1*x[16*g+2*j+1];
        }
    }
    return a;
}
#if defined(X86) && defined(__GNUC__)
__attribute__((target("avx2")))
static float avx_row(const uint8_t *c, const float *s,const float *x,size_t n) {
    __m256 a=_mm256_setzero_ps(), b=a;
    const __m128i m=_mm_set1_epi8(15);
    const __m256i seven=_mm256_set1_epi32(7);
    for(size_t g=0;g<n/16;g++) {
        __m128i raw=_mm_loadl_epi64((const __m128i*)(c+8*g));
        __m128i lo=_mm_and_si128(raw,m), hi=_mm_and_si128(_mm_srli_epi16(raw,4),m);
        __m128i z=_mm_unpacklo_epi8(lo,hi);
        __m256 w0=_mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(z),seven));
        __m256 w1=_mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(_mm_srli_si128(z,8)),seven));
        __m256 sc=_mm256_set1_ps(s[g]);
        w0=_mm256_mul_ps(w0,sc);w1=_mm256_mul_ps(w1,sc);
        a=_mm256_add_ps(a,_mm256_mul_ps(w0,_mm256_loadu_ps(x+16*g)));
        b=_mm256_add_ps(b,_mm256_mul_ps(w1,_mm256_loadu_ps(x+16*g+8)));
    }
    a=_mm256_add_ps(a,b);
    float v[8];_mm256_storeu_ps(v,a);
    float sum=0;for(int j=0;j<8;j++)sum+=v[j];
    return sum;
}
#endif
// Caller validates trusted tensor buffers and weights. Explicit finite output and bounds.
int direct_gemv(const uint8_t*c,const float*s,const float*x,float*y,size_t rows,size_t width,int mode) {
    if(!c||!s||!x||!y||!rows||!width||width%16||rows>262144||width>65536||rows>SIZE_MAX/width||mode<0||mode>1)return 1;
    if(mode&&!direct_avx2())return 2;
    for(size_t j=0;j<width;j++)if(!isfinite(x[j]))return 3;
    for(size_t i=0;i<rows;i++){
        const uint8_t*cr=c+i*(width/2);const float*sr=s+i*(width/16);
        float value;
#if defined(X86) && defined(__GNUC__)
        if(mode)value=avx_row(cr,sr,x,width);else
#endif
        value=scalar_row(cr,sr,x,width);
        if(!isfinite(value))return 4;
        y[i]=value;
    }
    return 0;
}
