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

template< typename T >
struct trne
{
   T first;
   T second;
   T third;
};

template< typename T >
struct qrne
{
   union
   {
      struct
      {
         T first;
         T second;
         T third;
         T fourth;
      };
      T elements[ 4 ];
   };
};

namespace spliting_detail {

// double precision
static constexpr double DOUBLE_SPLITTER = 0x1p27 + 1.0;   // 2^27 + 1 = 134217729.0
static constexpr double DOUBLE_UNSCALE_FACTOR = 0x1p-28;  // 2^-28 = 3.7252902984619140625e-09
static constexpr double DOUBLE_RESCALE_FACTOR = 0x1p28;   // 2^28  = 268435456.0
static constexpr double DOUBLE_SPLIT_THRESH = 0x1p996;    // 2^996 ≈ 6.69692879491417e+299

// float precision
static constexpr float FLOAT_SPLITTER = 0x1p12f + 1.0f;  // 2^12 + 1 = 4097.0f
static constexpr float FLOAT_UNSCALE_FACTOR = 0x1p-13f;  // 2^-13 = 1.220703125e-04f
static constexpr float FLOAT_RESCALE_FACTOR = 0x1p13f;   // 2^13 = 8192.0f
static constexpr float FLOAT_SPLIT_THRESH = 0x1p115f;    // 2^115 ≈ 4.15383748682786e+34f

}

template< typename T, typename U, std::enable_if_t< std::is_floating_point_v< T >, int > = 0 >
__tnl_inline__ __cuda_callable__
constexpr rne< U >
split( T value )
{
   U high;
   U low;
   if constexpr( std::is_same_v< T, double > ) {
      U temp;
      if( value > spliting_detail::DOUBLE_SPLIT_THRESH || value < -spliting_detail::DOUBLE_SPLIT_THRESH ) {
         value *= spliting_detail::DOUBLE_UNSCALE_FACTOR;
         temp = spliting_detail::DOUBLE_SPLITTER * value;
         high = temp - ( temp - value );
         low = value - high;
         high *= spliting_detail::DOUBLE_RESCALE_FACTOR;
         low *= spliting_detail::DOUBLE_RESCALE_FACTOR;
      }
      else {
         temp = spliting_detail::DOUBLE_SPLITTER * value;
         high = temp - ( temp - value );
         low = value - high;
      }
      return { static_cast< U >( high ), static_cast< U >( low ) };
   }
   else if constexpr( std::is_same_v< T, float > ) {
      U temp;
      if( value > spliting_detail::FLOAT_SPLIT_THRESH || value < -spliting_detail::FLOAT_SPLIT_THRESH ) {
         value *= spliting_detail::FLOAT_UNSCALE_FACTOR;
         temp = spliting_detail::FLOAT_SPLITTER * value;
         high = temp - ( temp - value );
         low = value - high;
         high *= spliting_detail::FLOAT_RESCALE_FACTOR;
         low *= spliting_detail::FLOAT_RESCALE_FACTOR;
      }
      else {
         temp = spliting_detail::FLOAT_SPLITTER * value;
         high = temp - ( temp - value );
         low = value - high;
      }
      return { static_cast< U >( high ), static_cast< U >( low ) };
   }
   // TODO: Add half-precision support here if needed
}

template< typename T, std::enable_if_t< std::is_floating_point_v< T >, int > = 0 >
__cuda_callable__
constexpr __tnl_inline__ rne< T >
quick_two_sum( const T a, const T b )
{
  const T s = add_rn(a, b);
  const T z = add_rn(s, -a);
  const T err = add_rn(b, -z);
  return {s, err};
}

template< typename T, std::enable_if_t< std::is_floating_point_v< T >, int > = 0 >
__cuda_callable__
constexpr __tnl_inline__ rne< T >
quick_two_diff( const T a, const T b )
{
  const T s = add_rn(a, -b);
  const T z = add_rn(a, -s);
  const T err = add_rn(z, -b);
  return{s, err} ;
}

// computes sum of a, b, c.
// if the result does not fit in two doubles
// it returns their sum -s and errors of the two additions e1, e2 as {s, e1, e2}
// otherwise it returns {0.0, s, e1} or {0.0, s, e2}
template< typename T, std::enable_if_t< std::is_floating_point_v< T >, int > = 0 >
__cuda_callable__
constexpr __tnl_inline__ trne< T >
quick_three_accum( const T a, const T b, const T c )
{
   auto qts1 = quick_two_sum( b, c );
   auto qts2 = quick_two_sum( a, qts1.sum );

   if( qts2.error != 0.0f && qts1.error != 0.0f ) {
      return { qts2.sum, qts2.error, qts1.error };
   }
   if( qts1.error == 0.0f ) {
      return { 0.0f, qts2.sum, qts2.error };
   }
   return { 0.0f, qts2.sum, qts1.error };
}

template< typename T, std::enable_if_t< std::is_floating_point_v< T >, int > = 0 >
__cuda_callable__
constexpr __tnl_inline__ rne< T >
two_sum( const T a, const T b )
{
  const T s = add_rn(a, b);
  const T aa = add_rn(s, -b);
  const T bb = add_rn(s, -aa);
  const T da = add_rn(a, -aa);
  const T db = add_rn(b, -bb);
  const T err = add_rn(da, db);
  return {s, err};
}

template< typename T, std::enable_if_t< std::is_floating_point_v< T >, int > = 0 >
__cuda_callable__
constexpr __tnl_inline__ trne< T >
three_sum( const T a, const T b, const T c )
{
   auto ts1 = two_sum( a, b );
   auto ts2 = two_sum( c, ts1.sum );
   ts1 = two_sum( ts1.error, ts2.error );
   return {ts2.sum, ts1.sum, ts1.error};
}
template< typename T, std::enable_if_t< std::is_floating_point_v< T >, int > = 0 >
__cuda_callable__
constexpr __tnl_inline__ rne< T >
three_sum2( const T a, const T b, const T c )
{
   auto ts1 = two_sum( a, b );
   auto ts2 = two_sum( c, ts1.sum );

   return {ts2.sum, add_rn( ts1.error, ts2.error )};
}

template< typename T, std::enable_if_t< std::is_floating_point_v< T >, int > = 0 >
__cuda_callable__
constexpr __tnl_inline__ rne< T >
two_diff( const T a, const T b )
{
   const T s  = add_rn(a, -b);
   const T bb = add_rn(s, -a);
   const T aa = add_rn(s, -bb);
   const T da = add_rn(a, -aa);
   const T db = add_rn(b, bb);
   const T err = add_rn(da, -db);
   return {s, err};
}

template< typename T, std::enable_if_t< std::is_floating_point_v< T >, int > = 0 >
__cuda_callable__
constexpr __tnl_inline__ rne< T >
two_prod( const T a, const T b )
{
#ifdef __CUDA_ARCH__
   const T p = mul_rn( a, b );
   const T err = fma_rn( a, b, -p );
   return { p, err };

#else
   #ifdef FP_FAST_FMA

   const T p = mul_rn( a, b );
   const T err = fma_rn( a, b, -p );
   return { p, err };

   #else

   const T p = mul_rn( a, b );
   const auto sp = split< T, T >( a );
   const T a_hi = sp.sum;
   const T a_lo = sp.error;
   const auto sp2 = split< T, T >( b );
   const T b_hi = sp2.sum;
   const T b_lo = sp2.error;
   const T ab_hh = mul_rn(a_hi, b_hi);           // a_hi * b_hi
   const T tmp1 = add_rn(ab_hh, -p);             // (a_hi * b_hi - p)
   const T ab_hl = mul_rn(a_hi, b_lo);           // a_hi * b_lo
   const T tmp2 = add_rn(tmp1, ab_hl);           // (a_hi * b_hi - p) + a_hi * b_lo
   const T ab_lh = mul_rn(a_lo, b_hi);           // a_lo * b_hi
   const T tmp3 = add_rn(tmp2, ab_lh);           // ((a_hi * b_hi - p) + a_hi * b_lo + a_lo * b_hi)
   const T ab_ll = mul_rn(a_lo, b_lo);           // a_lo * b_lo
   const T err = add_rn(tmp3, ab_ll);            // ((a_hi * b_hi - p) + a_hi * b_lo + a_lo * b_hi) + a_lo * b_lo
   return { p, err };
   #endif

#endif
}

template< typename T, std::enable_if_t< std::is_floating_point_v< T >, int > = 0 >
__cuda_callable__
constexpr rne< T >
two_sqr( const T a )
{
#ifdef __CUDA_ARCH__
   const T p = mul_rn( a, a );
   const T err = fma_rn( a, a, -p );
   return { p, err };

#else
   #ifdef FP_FAST_FMA

   const T p = mul_rn( a, a );
   const T err = fma_rn( a, a, -p );
   return { p, err };

   #else
   const T q = mul_rn( a, a );
   auto sp = split< T, T >( a );
   const T hi = sp.sum;
   const T lo = sp.error;
   constexpr T no2 = static_cast< T >( 2.0 );
   const T err = add_rn( add_rn( add_rn( mul_rn( hi, hi ), -q ), mul_rn( no2, mul_rn( hi, lo ) ) ),
                         mul_rn( lo, lo ) );  // ( ( hi * hi - q ) + 2.0F * hi * lo ) + lo * lo;
   return { q, err };
   #endif
#endif
}

template< typename T, std::enable_if_t< std::is_floating_point_v< T >, int > = 0 >
__cuda_callable__
__tnl_inline__ constexpr T
nint( const T d )
{
   if( d == std::floor( d ) )
      return d;
   return std::floor( d + 0.5F );
}

template< typename T, std::enable_if_t< std::is_floating_point_v< T >, int > = 0 >
__cuda_callable__
__tnl_inline__ constexpr T
aint( const T d )
{
   return ( d >= 0.0F ) ? std::floor( d ) : std::ceil( d );
}

template< typename T, std::enable_if_t< std::is_floating_point_v< T >, int > = 0 >
__cuda_callable__
__tnl_inline__ constexpr qrne< T >
quick_renorm( const T& c0, const T& c1, const T& c2, const T& c3, const T& c4 )
{
   auto qs1 = quick_two_sum( c3, c4 );
   auto qs2 = quick_two_sum( c2, qs1.sum );
   auto qs3 = quick_two_sum( c1, qs2.sum );
   auto qs4 = quick_two_sum( c0, qs3.sum );

   qs1 = quick_two_sum( qs2.error, qs1.error );
   qs2 = quick_two_sum( qs3.error, qs1.sum );
   qs3 = quick_two_sum( qs4.error, qs2.sum );

   qs1 = quick_two_sum( qs2.error, qs1.error );
   qs2 = quick_two_sum( qs3.error, qs1.sum );

   return { qs4.sum, qs3.sum, qs2.sum, add_rn( qs1.error, qs2.error ) };
}

template< typename T, std::enable_if_t< std::is_floating_point_v< T >, int > = 0 >
__cuda_callable__
__tnl_inline__ constexpr qrne< T >
renorm( const T& c0, const T& c1, const T& c2, const T& c3 )
{
   if( std::isinf( c0 ) )
      return { c0, c1, c2, c3 };

   auto qs1 = quick_two_sum( c2, c3 );
   auto qs2 = quick_two_sum( c1, qs1.sum );
   auto qs3 = quick_two_sum( c0, qs2.sum );

   if( qs3.error != 0.0 ) {
      qs2 = quick_two_sum( qs3.error, qs2.error );
      if( qs2.error != 0.0 ) {
         qs1 = quick_two_sum( qs2.error, qs1.error );
         return { qs3.sum, qs2.sum, qs1.sum, qs1.error };
      }
      else {
         qs1 = quick_two_sum( qs2.sum, qs1.error );
         return { qs3.sum, qs1.sum, qs1.error, 0.0f };
      }
   }
   else {
      qs2 = quick_two_sum( qs3.sum, qs2.error );
      if( qs2.error != 0.0 ) {
         qs1 = quick_two_sum( qs2.error, qs1.error );
         return { qs2.sum, qs1.sum, qs1.error, 0.0f };
      }
      else {
         qs1 = quick_two_sum( qs2.sum, qs1.error );
         return { qs1.sum, qs1.error, 0.0f, 0.0f };
      }
   }
}
template< typename T, std::enable_if_t< std::is_floating_point_v< T >, int > = 0 >
__cuda_callable__
__tnl_inline__ constexpr qrne< T >
renorm( const T& c0, const T& c1, const T& c2, const T& c3, const T& c4 )
{
 /*  if( std::isnan( c0 ) )
      return { c0, c1, c2, c3 };

   auto qts1 = quick_two_sum( c3, c4 );
   auto qts2 = quick_two_sum( c2, qts1.sum );
   auto qts3 = quick_two_sum( c1, qts2.sum );
   auto qts4 = quick_two_sum( c0, qts3.sum );

   if( qts4.error != 0.0 ) {
      qts3 = quick_two_sum( qts4.error, qts3.error );
      if( qts3.error != 0.0 ) {
         qts2 = quick_two_sum( qts3.error, qts2.error );
         if( qts2.error != 0.0 ) {
            qts2.error += qts1.error;
            return { qts4.sum, qts3.sum, qts2.sum, qts2.error };
         }
         else {
            qts1 = quick_two_sum( qts2.sum, qts1.error );
            return { qts4.sum, qts3.sum, qts1.sum, qts1.error };
         }
      }
      else {
         qts2 = quick_two_sum( qts3.sum, qts2.error );
         if( qts2.error != 0.0 ) {
            qts1 = quick_two_sum( qts2.error, qts1.error );
            return { qts4.sum, qts2.sum, qts1.sum, qts1.error };
         }
         else {
            qts1 = quick_two_sum( qts2.sum, qts1.error );
            return { qts4.sum, qts1.sum, qts1.error, 0.0f };
         }
      }
   }
   else {
      qts3 = quick_two_sum( qts4.sum, qts3.error );
      if( qts3.error != 0.0 ) {
         qts4 = quick_two_sum( qts3.error, qts2.error );
         if( qts4.error != 0.0 ) {
            qts2 = quick_two_sum( qts4.error, qts1.error );
            printf("Last -3 \n");
            return { qts3.sum, qts4.sum, qts2.sum, qts2.error };
         }
         else {
            qts2 = quick_two_sum( qts3.sum, qts1.error );
            printf("Last -2 \n");
            return { qts3.sum, qts2.sum, qts2.error, 0.0f };
         }
      }
      else {
         qts4 = quick_two_sum( qts3.sum, qts2.error );
         if( qts4.error != 0.0 ) {
            qts2 = quick_two_sum( qts4.error, qts1.error );
            printf("Last -1 \n");
            return { qts4.sum, qts2.sum, qts2.error, 0.0f };
         }
         else {
            qts2 = quick_two_sum( qts4.sum, qts1.error );
            printf("Last\n");
            return { qts2.sum, qts2.error, 0.0f, 0.0f };
         }
      }
   }*/

 if (std::isnan(c0) || std::isinf(c0))
      return { c0, c1, c2, c3 };

   T t0, t1, t2, t3, t4;

   auto s0 = quick_two_sum(c3, c4);        // t0 = c3 + c4
   auto s1 = quick_two_sum(c2, s0.sum);    // t1 = c2 + (c3 + c4)
   auto s2 = quick_two_sum(c1, s1.sum);    // t2 = c1 + ...
   auto s3 = quick_two_sum(c0, s2.sum);    // t3 = final sum

   t0 = s3.sum;
   t1 = s3.error;
   t2 = s2.error;
   t3 = s1.error;
   t4 = s0.error;

   if (t1 != 0.0) {
      auto q1 = quick_two_sum(t1, t2);
      t1 = q1.sum;
      T e1 = q1.error;

      if (e1 != 0.0) {
         auto q2 = quick_two_sum(e1, t3);
         t2 = q2.sum;
         T e2 = q2.error;

         if (e2 != 0.0) {
            t3 = e2 + t4;
            return { t0, t1, t2, t3 };
         } else {
            auto q3 = quick_two_sum(t2, t4);
            return { t0, t1, q3.sum, q3.error };
         }
      } else {
         auto q2 = quick_two_sum(t1, t3);
         t1 = q2.sum;
         if (q2.error != 0.0) {
            auto q3 = quick_two_sum(q2.error, t4);
            return { t0, t1, q3.sum, q3.error };
         } else {
            auto q3 = quick_two_sum(t1, t4);
            return { t0, q3.sum, q3.error, T(0.0) };
         }
      }
   } else {
      auto q1 = quick_two_sum(t0, t2);
      t0 = q1.sum;
      T e1 = q1.error;

      if (e1 != 0.0) {
         auto q2 = quick_two_sum(e1, t3);
         t1 = q2.sum;
         T e2 = q2.error;

         if (e2 != 0.0) {
            auto q3 = quick_two_sum(e2, t4);
            return { t0, t1, q3.sum, q3.error };
         } else {
            auto q3 = quick_two_sum(t1, t4);
            return { t0, q3.sum, q3.error, T(0.0) };
         }
      } else {
         auto q2 = quick_two_sum(t0, t3);
         t0 = q2.sum;
         if (q2.error != 0.0) {
            auto q3 = quick_two_sum(q2.error, t4);
            return { t0, q3.sum, q3.error, T(0.0) };
         } else {
            auto q3 = quick_two_sum(t0, t4);
            return { q3.sum, q3.error, T(0.0), T(0.0) };
         }
      }
   }
}  // namespace TNL::Arithmetics
}  //namespace TNL::Arithmetics

#endif  //ERRORFREEOPS.H
