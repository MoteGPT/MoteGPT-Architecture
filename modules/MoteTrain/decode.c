#include <stdint.h>
#include <stddef.h>
#include <math.h>
#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#define X86 1
#endif

int tile_has_avx2(void){
#if defined(X86) && defined(__GNUC__)
 __builtin_cpu_init();return !!__builtin_cpu_supports("avx2");
#else
 return 0;
#endif
}
static float scalar_at(const uint8_t*c,const float*s,const float*t,size_t k){
 uint8_t b=c[k/2];unsigned n=k%2?b>>4:b&15;return t[n]*s[k/64];
}
#if defined(X86) && defined(__GNUC__)
__attribute__((target("avx2")))
static __m256 lut(__m256i ci,__m256 low,__m256 high){
 __m256 a=_mm256_permutevar8x32_ps(low,ci),b=_mm256_permutevar8x32_ps(high,ci);
 return _mm256_blendv_ps(a,b,_mm256_castsi256_ps(_mm256_cmpgt_epi32(ci,_mm256_set1_epi32(7))));
}
__attribute__((target("avx2")))
static void blocks(const uint8_t*c,const float*s,const float*t,float*y,size_t first,size_t stop){
 __m256 low=_mm256_loadu_ps(t),high=_mm256_loadu_ps(t+8);
 __m128i mask=_mm_set1_epi8(15);
 for(size_t k=first;k<stop;k+=64){
  __m256 scale=_mm256_set1_ps(s[k/64]);
  for(size_t j=0;j<4;j++){
   __m128i b=_mm_loadl_epi64((const __m128i*)(c+k/2+8*j));
   __m128i ci=_mm_unpacklo_epi8(_mm_and_si128(b,mask),_mm_and_si128(_mm_srli_epi16(b,4),mask));
   __m256 v0=_mm256_mul_ps(lut(_mm256_cvtepu8_epi32(ci),low,high),scale);
   __m256 v1=_mm256_mul_ps(lut(_mm256_cvtepu8_epi32(_mm_srli_si128(ci,8)),low,high),scale);
   _mm256_storeu_ps(y+(k-first)+16*j,v0);
   _mm256_storeu_ps(y+(k-first)+16*j+8,v1);
  }
 }
}
#endif
int tile_decode(const uint8_t*c,const float*s,const float*t,float*y,size_t rows,size_t width,size_t lo,size_t hi,int mode){
 if(!c||!s||!t||!y||!rows||!width||rows>262144||width>65536||rows>SIZE_MAX/width||lo>=hi||hi>rows||(hi-lo)>SIZE_MAX/sizeof(float)/width||mode<0||mode>1)return 1;
 if(mode&&!tile_has_avx2())return 2;
 size_t start=lo*width,end=hi*width,k=start;
#if defined(X86) && defined(__GNUC__)
 if(mode){
  while(k<end&&k%64){y[k-start]=scalar_at(c,s,t,k);k++;}
  size_t endblock=end-(end%64);
  if(k<endblock){blocks(c,s,t,y+k-start,k,endblock);k=endblock;}
 }
#endif
 while(k<end){y[k-start]=scalar_at(c,s,t,k);k++;}
 return 0;
}
