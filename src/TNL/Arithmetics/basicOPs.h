// SPDX-FileComment: This file is part of TNL - Template Numerical Library (https://tnl-project.org/)
// SPDX-License-Identifier: MIT

#ifndef BASICOPS_H
#define BASICOPS_H

#pragma once

#include <limits>
#include <TNL/Backend/Macros.h>
#include <cuda_runtime.h>

#if defined( __CUDACC__ )
   #define __tnl_inline__ __forceinline__
#elif defined( _MSC_VER )
   #define __tnl_inline__ __forceinline
#elif defined( __GNUC__ ) || defined( __clang__ )
   #define __tnl_inline__ __attribute__( ( always_inline ) ) inline
#else
   #define __tnl_inline__ inline
#endif

// Inspired by CAMPARY to ensure that we use round to nearest rounding mode in operations on CUDA, as well as the correct FMA
// ops

namespace TNL::Arithmetics {

template< typename T, typename U = T, std::enable_if_t< std::is_floating_point_v< T >, int > = 0 >
__cuda_callable__
static constexpr __tnl_inline__ T
add_rn( const T x, const T y )
{
#if defined __CUDA_ARCH__
   if constexpr( std::is_same_v< T, double > ) {
      return __dadd_rn( x, y );
   }
   else if constexpr( std::is_same_v< T, float > ) {
      return __fadd_rn( x, y );
   }
#else
   return x + y;
#endif
}

template< typename T, typename U = T, std::enable_if_t< std::is_floating_point_v< T >, int > = 0 >
__cuda_callable__
static constexpr __tnl_inline__ T
mul_rn( const T x, const T y )
{
#if defined __CUDA_ARCH__
   if constexpr( std::is_same_v< T, double > ) {
      return __dmul_rn( x, y );
   }
   else if constexpr( std::is_same_v< T, float > ) {
      return __fmul_rn( x, y );
   }
#else
   return x * y;
#endif
}

template< typename T, typename U = T, std::enable_if_t< std::is_floating_point_v< T >, int > = 0 >
__cuda_callable__
static constexpr __tnl_inline__ T
div_rn( const T x, const T y )
{
#if defined __CUDA_ARCH__
   if constexpr( std::is_same_v< T, double > ) {
      return __ddiv_rn( x, y );
   }
   else if constexpr( std::is_same_v< T, float > ) {
      return __fdiv_rn( x, y );
   }
#else
   return x / y;
#endif
}

template< typename T, typename U = T, std::enable_if_t< std::is_floating_point_v< T >, int > = 0 >
__cuda_callable__
static constexpr __tnl_inline__ T
fma_rn( const T x, const T y, const T z )
{
#if defined __CUDA_ARCH__
   if constexpr( std::is_same_v< T, double > ) {
      return __fma_rn( x, y, z );
   }
   else if constexpr( std::is_same_v< T, float > ) {
      return __fmaf_rn( x, y, z );
   }
#else
   #ifdef FP_FAST_FMA
   return fma( x, y, z );
   #else
   printf( "There is no FMA. Do not enable FP_FAST_FMA e.g. with -mfma." );
   return std::numeric_limits< T >::quiet_NaN();
   #endif
#endif
}

}  //namespace TNL::Arithmetics

#endif  //BASICOPS_H
