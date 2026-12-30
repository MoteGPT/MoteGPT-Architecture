#include <stddef.h>
#include <stdint.h>
#include <math.h>
#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#define X86 1
#endif
int nf4_has_avx2(void){
#if defined(X86) && defined(__GNUC__)
 __builtin_cpu_init();return !!__builtin_cpu_supports("avx2");
#else
 return 0;
#endif
}
static float scalar_row(const uint8_t*c,const float*s,const float*table,const float*x,size_t first,size_t n){
 float a=0;
 for(size_t j=0;j<n;j++){
  size_t k=first+j;
  uint8_t v=c[k/2];unsigned code=(k%2)?v>>4:v&15;
  float w=table[code]*s[k/64];
  a+=w*x[j];
 }
 return a;
}
#if defined(X86) && defined(__GNUC__)
__attribute__((target("avx2")))
static __m256 getvalues(__m256i ci,__m256 low,__m256 high){
 __m256 a=_mm256_permutevar8x32_ps(low,ci),b=_mm256_permutevar8x32_ps(high,ci);
 return _mm256_blendv_ps(a,b,_mm256_castsi256_ps(_mm256_cmpgt_epi32(ci,_mm256_set1_epi32(7))));
}
__attribute__((target("avx2")))
static float avx_row(const uint8_t*c,const float*s,const float*table,const float*x,size_t n){
 __m256 a=_mm256_setzero_ps(),b=a;
 __m128i mask=_mm_set1_epi8(15);
 __m256 low=_mm256_loadu_ps(table),high=_mm256_loadu_ps(table+8);
 for(size_t g=0;g<n/64;g++){
  __m256 scale=_mm256_set1_ps(s[g]);
  for(size_t j=0;j<4;j++){
   __m128i raw=_mm_loadl_epi64((const __m128i*)(c+32*g+8*j));
   __m128i code=_mm_unpacklo_epi8(_mm_and_si128(raw,mask),_mm_and_si128(_mm_srli_epi16(raw,4),mask));
   __m256 w0=_mm256_mul_ps(getvalues(_mm256_cvtepu8_epi32(code),low,high),scale);
   __m256 w1=_mm256_mul_ps(getvalues(_mm256_cvtepu8_epi32(_mm_srli_si128(code,8)),low,high),scale);
   a=_mm256_add_ps(a,_mm256_mul_ps(w0,_mm256_loadu_ps(x+64*g+16*j)));
   b=_mm256_add_ps(b,_mm256_mul_ps(w1,_mm256_loadu_ps(x+64*g+16*j+8)));
  }
 }
 a=_mm256_add_ps(a,b);float tmp[8];_mm256_storeu_ps(tmp,a);
 float out=0;for(int i=0;i<8;i++)out+=tmp[i];return out;
}
#endif
int nf4_direct_gemv(const uint8_t*c,const float*s,const float*table,const float*x,float*y,size_t rows,size_t width,int mode){
 if(!c||!s||!table||!x||!y||!rows||!width||rows>262144||width>65536||rows>SIZE_MAX/width||mode<0||mode>1)return 1;
 if(mode&&!nf4_has_avx2())return 2;
 for(size_t j=0;j<width;j++)if(!isfinite(x[j]))return 3;
 for(size_t i=0;i<rows;i++){
  float v;
#if defined(X86) && defined(__GNUC__)
  if(mode&&width%64==0)v=avx_row(c+i*(width/2),s+i*(width/64),table,x,width);else
#endif
  v=scalar_row(c,s,table,x,i*width,width);
  if(!isfinite(v))return 4;
  y[i]=v;
 }
 return 0;
}
