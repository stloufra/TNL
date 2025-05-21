// SPDX-FileComment: This file is part of TNL - Template Numerical Library (https://tnl-project.org/)
// SPDX-License-Identifier: MIT

#ifndef ERRORFREEOPS_H
#define ERRORFREEOPS_H

#pragma once

#include "basicOPs.h"

namespace TNL::Arithmetics {

template< typename T >
struct rne
{
   T sum;
   T error;
};

namespace spliting_detail {

    // double precision
    static constexpr double DOUBLE_SPLITTER       = 0x1p27 + 1.0;          // 2^27 + 1 = 134217729.0
    static constexpr double DOUBLE_UNSCALE_FACTOR = 0x1p-28;               // 2^-28 = 3.7252902984619140625e-09
    static constexpr double DOUBLE_RESCALE_FACTOR = 0x1p28;                // 2^28  = 268435456.0
    static constexpr double DOUBLE_SPLIT_THRESH   = 0x1p996;               // 2^996 ≈ 6.69692879491417e+299

    // float precision
    static constexpr float FLOAT_SPLITTER         = 0x1p12f + 1.0f;        // 2^12 + 1 = 4097.0f
    static constexpr float FLOAT_UNSCALE_FACTOR   = 0x1p-13f;              // 2^-13 = 1.220703125e-04f
    static constexpr float FLOAT_RESCALE_FACTOR   = 0x1p13f;               // 2^13 = 8192.0f
    static constexpr float FLOAT_SPLIT_THRESH     = 0x1p115f;              // 2^115 ≈ 4.15383748682786e+34f

}

template< typename T, typename U, std::enable_if_t< std::is_floating_point_v< T >, int > = 0 >
inline __cuda_callable__
constexpr rne< U >
split( T value )
{
    U high;
    U low;
    if constexpr ( std::is_same_v<T, double> ) {
        U temp;
        if ( value > spliting_detail::DOUBLE_SPLIT_THRESH || value < -spliting_detail::DOUBLE_SPLIT_THRESH ) {
            value *= spliting_detail::DOUBLE_UNSCALE_FACTOR;
            temp = spliting_detail::DOUBLE_SPLITTER * value;
            high = temp - ( temp - value );
            low = value - high;
            high *= spliting_detail::DOUBLE_RESCALE_FACTOR;
            low  *= spliting_detail::DOUBLE_RESCALE_FACTOR;
        } else {
            temp = spliting_detail::DOUBLE_SPLITTER * value;
            high = temp - ( temp - value );
            low = value - high;
        }
        return { static_cast<U>(high), static_cast<U>(low) };
    }
    else if constexpr ( std::is_same_v<T, float> ) {
        U temp;
        if ( value > spliting_detail::FLOAT_SPLIT_THRESH || value < -spliting_detail::FLOAT_SPLIT_THRESH ) {
            value *= spliting_detail::FLOAT_UNSCALE_FACTOR;
            temp = spliting_detail::FLOAT_SPLITTER * value;
            high = temp - ( temp - value );
            low = value - high;
            high *= spliting_detail::FLOAT_RESCALE_FACTOR;
            low  *= spliting_detail::FLOAT_RESCALE_FACTOR;
        } else {
            temp = spliting_detail::FLOAT_SPLITTER * value;
            high = temp - ( temp - value );
            low = value - high;
        }
        return { static_cast<U>(high), static_cast<U>(low) };
    }
    // TODO: Add half-precision support here if needed
}

template< typename T, std::enable_if_t< std::is_floating_point_v< T >, int > = 0 >
__cuda_callable__
constexpr inline rne< T >
quick_two_sum( const T a, const T b )
{
   T s = a + b;
   T err = b - ( s - a );
   return { s, err };
}

template< typename T, std::enable_if_t< std::is_floating_point_v< T >, int > = 0 >
__cuda_callable__
constexpr inline rne< T >
quick_two_diff( const T a, const T b )
{
   T s = a - b;
   T err = ( a - s ) - b;
   return { s, err };
}

template< typename T, std::enable_if_t< std::is_floating_point_v< T >, int > = 0 >
__cuda_callable__
constexpr inline rne< T >
two_sum( const T a, const T b )
{
   T s = a + b;
   T bb = s - a;
   T err = ( a - ( s - bb ) ) + ( b - bb );
   return { s, err };
}

template< typename T, std::enable_if_t< std::is_floating_point_v< T >, int > = 0 >
__cuda_callable__
constexpr inline rne< T >
two_diff( const T a, const T b )
{
   T s = a - b;
   T bb = s - a;
   T err = ( a - ( s - bb ) ) - ( b + bb );
   return { s, err };
}

template< typename T, std::enable_if_t< std::is_floating_point_v< T >, int > = 0 >
__cuda_callable__
constexpr inline rne< T >
two_prod( const T a, const T b )
{
#ifdef __CUDA_ARCH__

   if constexpr( std::is_same_v< T, double > ) {
      const T p =__dmul_rn(a,b);
      T err = __fma_rn(a, b, -p);
      return{p, err};
   }
   else {
      const T p = __fmul_rn(a,b);
      T err = __fmaf_rn(a, b, -p);
      return{p, err};
   }

#else

   T a_hi;
   T a_lo;
   T b_hi;
   T b_lo;
   T p = a * b;
   auto sp = split<T,T>( a );
   a_hi = sp.sum;
   a_lo = sp.error;
   auto sp2 = split<T,T>( b );
   b_hi = sp2.sum;
   b_lo = sp2.error;
   T err = ( ( a_hi * b_hi - p ) + a_hi * b_lo + a_lo * b_hi ) + a_lo * b_lo;
   return { p, err };
#endif
}

template< typename T, std::enable_if_t< std::is_floating_point_v< T >, int > = 0 >
__cuda_callable__
constexpr rne< T >
two_sqr( const T a )
{
   T hi;
   T lo;
   T q = a * a;
   auto sp = split<T,T>( a );
   hi = sp.sum;
   lo = sp.error;
   T err = ( ( hi * hi - q ) + 2.0F * hi * lo ) + lo * lo;
   return { q, err };
}

template< typename T, std::enable_if_t< std::is_floating_point_v< T >, int > = 0 >
__cuda_callable__
inline constexpr T
nint( const T d )
{
   if( d == std::floor( d ) )
      return d;
   return std::floor( d + 0.5F );
}

template< typename T, std::enable_if_t< std::is_floating_point_v< T >, int > = 0 >
__cuda_callable__
inline constexpr T
aint( const T d )
{
   return ( d >= 0.0F ) ? std::floor( d ) : std::ceil( d );
}

}  // namespace TNL::Arithmetics

#endif  //ERRORFREEOPS.H
