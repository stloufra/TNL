// SPDX-FileComment: This file is part of TNL - Template Numerical Library (https://tnl-project.org/)
// SPDX-License-Identifier: MIT

/***
 * Authors:
 * Oberhuber Tomas, tomas.oberhuber@fjfi.cvut.cz
 * Matěj Novotný
 * Daniel Simon, dansimon93@gmail.com
 */

#ifndef TNL_Arithmetics_QUAD_HPP
#define TNL_Arithmetics_QUAD_HPP

#pragma once
#include <cmath>
#include <cstdio>
#include <TNL/Assert.h>
#include "Quad.h"

#define ABS( n ) ( ( n ) > 0 ? ( n ) : -( n ) )

namespace TNL::Arithmetics {
template< typename T >
__cuda_callable__
constexpr Quad< T >::Quad( T hh, T hl, T lh, T ll )
{
   data[ 0 ] = hh;
   data[ 1 ] = hl;
   data[ 2 ] = lh;
   data[ 3 ] = ll;
}

template< class T >
__cuda_callable__
constexpr Quad< T >::Quad( const int& value )
{
   data[ 0 ] = static_cast< T >( value );
   data[ 1 ] = 0.f;
   data[ 2 ] = 0.f;
   data[ 3 ] = 0.f;
}

template< typename T >
template< typename U, std::enable_if_t< std::is_same_v< U, float >, int > >
__cuda_callable__
constexpr Quad< T >::Quad( const U rhs )
{
   if constexpr( std::is_same_v< T, float > ) {
      data[ 0 ] = rhs;
      data[ 1 ] = 0.f;
      data[ 2 ] = 0.f;
      data[ 3 ] = 0.f;
   }
   else {
      data[ 0 ] = static_cast< T >( rhs );
      data[ 1 ] = 0.0;
      data[ 2 ] = 0.0;
      data[ 3 ] = 0.0;
   }
}

template< typename T >
template< typename U, std::enable_if_t< std::is_same_v< U, double >, int > >
__cuda_callable__
constexpr Quad< T >::Quad( const U rhs )
{
   if constexpr( std::is_same_v< T, float > ) {
      auto sp = split< double, float >( rhs );
      double error = rhs - (double) sp.sum - (double) sp.error;
      auto qts = two_sum( sp.error, (float) error );
      data[ 0 ] = sp.sum;
      data[ 1 ] = qts.sum;
      data[ 2 ] = qts.error;
      data[ 3 ] = 0.f;
   }
   else {
      data[ 0 ] = rhs;
      data[ 1 ] = 0.0;
      data[ 2 ] = 0.0;
      data[ 3 ] = 0.0;
   }
}

template< typename T >
__cuda_callable__
constexpr Quad< T >::Quad( const Double< T >& rhs )
{
   data[ 0 ] = rhs[ 0 ];
   data[ 1 ] = rhs[ 1 ];
   data[ 2 ] = static_cast< T >( 0.0 );
   data[ 3 ] = static_cast< T >( 0.0 );
}

//TODO check correctness for the Quad<double> to Quad<float> conversion
template< typename T >
template< typename U >
__cuda_callable__
constexpr Quad< T >::Quad( const Quad< U >& Other )
{
   if constexpr( std::is_same_v< T, float > && std::is_same_v< U, double > ) {
      /*auto sp = split< double, float >( Other[ 0 ] );
      data[ 0 ] = sp.sum;
      auto sp2 = split< double, float >( Other[ 1 ] );
      auto ts = two_sum( sp.error, sp2.sum );
      data[ 1 ] = ts.sum;
      auto ts2 = two_sum( sp2.error, ts.error );
      data[ 2 ] = ts2.sum;
      data[ 3 ] = ts2.error;*/
      auto sp = split< double, float >( Other[ 0 ] );
      auto sp2 = split< double, float >( Other[ 1 ] );
      auto sp3 = split< double, float >( Other[ 2 ] );
      auto res = renorm( sp.sum, sp.error, sp2.sum, sp2.error, sp3.sum );
      data[ 0 ] = res.first;
      data[ 1 ] = res.second;
      data[ 2 ] = res.third;
      data[ 3 ] = res.fourth;
   }
   else if constexpr( std::is_same_v< U, float > && std::is_same_v< T, double > ) {
      /* auto ts = two_sum( static_cast< T >( Other[ 0 ] ), static_cast< T >( Other[ 1 ] ) );  //should be without error
       auto ts2 = two_sum( static_cast< T >( Other[ 2 ] ), ts.sum );
       data[ 0 ] = ts2.sum;
       auto ts3 = two_sum( static_cast< T >( Other[ 3 ] ), ts2.error );
       data[ 1 ] = ts3.sum;
       data[ 2 ] = ts3.error;
       data[ 3 ] = 0.0;*/
      auto res = renorm( static_cast< T >( Other[ 0 ] ),
                         static_cast< T >( Other[ 1 ] ),
                         static_cast< T >( Other[ 2 ] ),
                         static_cast< T >( Other[ 3 ] ) );
      data[ 0 ] = res.first;
      data[ 1 ] = res.second;
      data[ 2 ] = res.third;
      data[ 3 ] = res.fourth;
   }
   else {
      TNL_ASSERT_TRUE( 1, "Can't convert Quad<T> from Quad<U> for this specific set." );
   }
}

//TODO check correctness for the Quad<double> to Quad<float> conversion
template< typename T >
template< typename U >
__cuda_callable__
constexpr Quad< T >&
Quad< T >::operator=( const Quad< U >& Other )
{
   if constexpr( std::is_same_v< T, float > && std::is_same_v< U, double > ) {
      auto sp = split< double, float >( Other[ 0 ] );
      data[ 0 ] = sp.sum;
      auto sp2 = split< double, float >( Other[ 1 ] );
      auto ts = two_sum( sp.error, sp2.sum );
      data[ 1 ] = ts.sum;
      auto ts2 = two_sum( sp2.error, ts.error );
      data[ 2 ] = ts2.sum;
      data[ 3 ] = ts2.error;
   }
   else if constexpr( std::is_same_v< U, float > && std::is_same_v< T, double > ) {
      auto ts = two_sum( static_cast< T >( Other[ 0 ] ), static_cast< T >( Other[ 1 ] ) );  //should be without error
      auto ts2 = two_sum( static_cast< T >( Other[ 2 ] ), ts.sum );
      data[ 0 ] = ts2.sum;
      auto ts3 = two_sum( static_cast< T >( Other[ 3 ] ), ts2.error );
      data[ 1 ] = ts3.sum;
      data[ 2 ] = ts3.error;
      data[ 3 ] = 0.0;
   }
   else {
      TNL_ASSERT_TRUE( 1, "Can't convert Quad<T> from Quad<U> for this specific set." );
   }
   return *this;
}

template< typename T >
__cuda_callable__
constexpr T&
Quad< T >::operator[]( int idx )
{
   TNL_ASSERT_GE( idx, 0, "Can't access element of TNL::Quad<T> at index lower than 0." );
   TNL_ASSERT_LE( idx, 3, "Can't access element of TNL::Quad<T> at index higher than 1." );
   return data[ idx ];
}

template< typename T >
__cuda_callable__
constexpr const T&
Quad< T >::operator[]( int idx ) const
{
   TNL_ASSERT_GE( idx, 0, "Can't access element of TNL::Quad<T> at index lower than 0." );
   TNL_ASSERT_LE( idx, 3, "Can't access element of TNL::Quad<T> at index higher than 1." );
   return data[ idx ];
}

template< typename T >
__cuda_callable__
constexpr Quad< T >::operator T() const
{
   return data[ 0 ];
}

//--------------ADDS-------------
template< typename T >
__cuda_callable__
constexpr __tnl_inline__ Quad< T >
Quad< T >::ieee_add( const Quad< T >& a, const Quad< T >& b )
{
   int i, j, k;
   i = j = k = 0;

   rne< T > uv;
   trne< T > ts;
   qrne< T > x = { 0.0, 0.0, 0.0, 0.0 };

   if( std::abs( a[ i ] ) > std::abs( b[ j ] ) )
      uv.sum = a[ i++ ];
   else
      uv.sum = b[ j++ ];
   if( std::abs( a[ i ] ) > std::abs( b[ j ] ) )
      uv.error = a[ i++ ];
   else
      uv.error = b[ j++ ];

   uv = quick_two_sum( uv.sum, uv.error );

   while( k < 4 ) {
      if( i >= 4 && j >= 4 ) {
         x.elements[ k ] = uv.sum;
         if( k < 3 )
            x.elements[ ++k ] = uv.error;
         break;
      }

      if( i >= 4 )
         ts.third = b[ j++ ];
      else if( j >= 4 )
         ts.third = a[ i++ ];
      else if( std::abs( a[ i ] ) > std::abs( b[ j ] ) ) {
         ts.third = a[ i++ ];
      }
      else
         ts.third = b[ j++ ];

      ts = quick_three_accum( uv.sum, uv.error, ts.third );
      uv = { ts.second, ts.third };

      if( ts.first != 0.0 ) {
         x.elements[ k++ ] = ts.first;
      }
   }

   for( k = i; k < 4; k++ )
      x.elements[ 3 ] += a[ k ];
   for( k = j; k < 4; k++ )
      x.elements[ 3 ] += b[ k ];

   x = renorm( x.elements[ 0 ], x.elements[ 1 ], x.elements[ 2 ], x.elements[ 3 ] );
   return { x.elements[ 0 ], x.elements[ 1 ], x.elements[ 2 ], x.elements[ 3 ] };
}

template< typename T >
__cuda_callable__
constexpr __tnl_inline__ Quad< T >
Quad< T >::sloppy_add( const Quad< T >& a, const Quad< T >& b )
{
   T s0, s1, s2, s3;
   T t0, t1, t2, t3;

   T v0, v1, v2, v3;
   T u0, u1, u2, u3;
   T w0, w1, w2, w3;

   s0 = add_rn( a[ 0 ], b[ 0 ] );
   s1 = add_rn( a[ 1 ], b[ 1 ] );
   s2 = add_rn( a[ 2 ], b[ 2 ] );
   s3 = add_rn( a[ 3 ], b[ 3 ] );

   v0 = add_rn( s0, -a[ 0 ] );
   v1 = add_rn( s1, -a[ 1 ] );
   v2 = add_rn( s2, -a[ 2 ] );
   v3 = add_rn( s3, -a[ 3 ] );

   u0 = add_rn( s0, -v0 );
   u1 = add_rn( s1, -v1 );
   u2 = add_rn( s2, -v2 );
   u3 = add_rn( s3, -v3 );

   w0 = add_rn( a[ 0 ], -u0 );
   w1 = add_rn( a[ 1 ], -u1 );
   w2 = add_rn( a[ 2 ], -u2 );
   w3 = add_rn( a[ 3 ], -u3 );

   u0 = add_rn( b[ 0 ], -v0 );
   u1 = add_rn( b[ 1 ], -v1 );
   u2 = add_rn( b[ 2 ], -v2 );
   u3 = add_rn( b[ 3 ], -v3 );

   t0 = add_rn( w0, u0 );
   t1 = add_rn( w1, u1 );
   t2 = add_rn( w2, u2 );
   t3 = add_rn( w3, u3 );

   const auto ts = two_sum( s1, t0 );
   const auto ths = three_sum( s2, ts.error, t1 );
   const auto ts2 = three_sum2( s3, ths.second, t2 );
   t0 = ts2.error + ths.third + t3;

   /* renormalize */
   const auto ren = renorm( s0, ts.sum, ths.first, ts2.sum, t0 );
   return { ren.first, ren.second, ren.third, ren.fourth };
}

template< typename T, typename U, std::enable_if_t< std::is_arithmetic_v< U > || std::is_same_v< U, Quad< T > >, int > >
__cuda_callable__
constexpr Quad< T >
operator+( const Quad< T >& A, const U& b )
{
   if constexpr( std::is_same_v< U, double > && std::is_same_v< T, float > ) {
      return A + Quad< T >( b );
   }
   else {
      const auto qts1 = two_sum( A[ 0 ], static_cast< T >( b ) );
      const auto qts2 = two_sum( A[ 1 ], qts1.error );
      const auto qts3 = two_sum( A[ 2 ], qts2.error );
      const auto qts4 = two_sum( A[ 3 ], qts3.error );

      const auto r = renorm( qts1.sum, qts2.sum, qts3.sum, qts4.sum, qts4.error );
      return { r.first, r.second, r.third, r.fourth };
   }
}

template< typename T >
__cuda_callable__
constexpr Quad< T >
operator+( const Quad< T >& A, const Double< T >& B )
{
   const auto s0 = two_sum( A[ 0 ], B[ 0 ] );
   const auto s1 = two_sum( A[ 1 ], B[ 1 ] );
   const auto s1a = two_sum( s1.sum, s0.error );
   const auto thr = three_sum( A[ 2 ], s1a.error, s1.error );
   const auto s2 = two_sum( thr.second, A[ 3 ] );
   const auto ren = renorm( s0.sum, s1a.sum, thr.first, s2.sum, add_rn( thr.third, s2.error ) );
   return { ren.first, ren.second, ren.third, ren.fourth };
}

template< typename T >
__cuda_callable__
constexpr Quad< T >
operator+( const Double< T >& A, const Quad< T >& B )
{
   return B + A;
}

template< typename T, typename U, std::enable_if_t< std::is_arithmetic_v< U > || std::is_same_v< U, Quad< T > >, int > >
__cuda_callable__
constexpr Quad< T >
operator+( const U& b, const Quad< T >& A )
{
   return A + b;
}

template< typename T >
__cuda_callable__
constexpr Quad< T >
operator+( const Quad< T >& A, const Quad< T >& B )
{
#ifndef ARITHMETICS_IEEE_ADD
   return Quad< T >::sloppy_add( A, B );
#else
   return Quad< T >::ieee_add( A, B );
#endif
}

template< typename T >
template< typename U >
__cuda_callable__
constexpr __tnl_inline__ Quad< T >&
Quad< T >::operator+=( const U& a )
{
   *this = *this + a;
   return *this;
}

template< typename T >
__cuda_callable__
constexpr Quad< T >&
Quad< T >::operator+=( const Double< T >& A )
{
   *this = *this + A;
   return *this;
}

template< typename T >
__cuda_callable__
constexpr Quad< T >&
Quad< T >::operator+=( const Quad< T >& A )
{
   *this = *this + A;
   return *this;
}

//--------------SUBS-------------
//UNARY MINUS
template< typename T >
__cuda_callable__
constexpr Quad< T >
Quad< T >::operator-() const
{
   return Quad< T >( -this->data[ 0 ], -this->data[ 1 ], -this->data[ 2 ], -this->data[ 3 ] );
}
template< typename T, typename U, std::enable_if_t< std::is_arithmetic_v< U > || std::is_same_v< U, Quad< T > >, int > >
__cuda_callable__
constexpr Quad< T >
operator-( const Quad< T >& A, const U& b )
{
   return A + ( -b );
}

template< typename T, typename U, std::enable_if_t< std::is_arithmetic_v< U > || std::is_same_v< U, Quad< T > >, int > >
__cuda_callable__
constexpr Quad< T >
operator-( const U& b, const Quad< T >& A )
{
   return b + ( -A );
}

template< typename T >
__cuda_callable__
constexpr Quad< T >
operator-( const Quad< T >& A, const Double< T >& B )
{
   return A + ( -B );
}

template< typename T >
__cuda_callable__
constexpr Quad< T >
operator-( const Double< T >& A, const Quad< T >& B )
{
   return A + ( -B );
}

template< typename T >
__cuda_callable__
constexpr Quad< T >
operator-( const Quad< T >& A, const Quad< T >& B )
{
   return A + ( -B );
}

template< typename T >
template< typename U >
__cuda_callable__
constexpr Quad< T >&
Quad< T >::operator-=( const U& a )
{
   *this = *this - a;
   return *this;
}

template< typename T >
__cuda_callable__
constexpr Quad< T >&
Quad< T >::operator-=( const Double< T >& a )
{
   *this = *this - a;
   return *this;
}

template< typename T >
__cuda_callable__
constexpr Quad< T >&
Quad< T >::operator-=( const Quad< T >& A )
{
   *this = *this - A;
   return *this;
}
//---------------MULTIPLICATION----------
//multiplication by number 2^n is errorless and can be done elementwise
template< typename T >
__cuda_callable__
constexpr Quad< T >
mul_pwr2( const Quad< T >& a, T b )
{
   return Quad< T >( a[ 0 ] * b, a[ 1 ] * b, a[ 2 ] * b, a[ 3 ] * b );
}

template< typename T, typename U, std::enable_if_t< std::is_arithmetic_v< U > || std::is_same_v< U, Quad< T > >, int > >
__cuda_callable__
constexpr Quad< T >
operator*( const Quad< T >& A, const U& b_ )
{
   if constexpr( std::is_same_v< U, double > && std::is_same_v< T, float > ) {
      return A * Quad< T >( b_ );
   }
   else if constexpr( std::is_same_v< U, float > && std::is_same_v< T, double > ) {
      double b = static_cast< double >( b_ );
      auto tp0 = two_prod( A[ 0 ], b );
      auto tp1 = two_prod( A[ 1 ], b );
      auto ts1 = two_sum( tp0.error, tp1.sum );
      auto tp2 = two_prod( A[ 2 ], b );

      auto ths = three_sum( ts1.error, tp1.error, tp2.sum );

      auto ths2 = three_sum2( ths.second, tp2.error, mul_rn( A[ 3 ], b ) );

      auto rn = renorm( tp0.sum, ts1.sum, ths.first, ths2.sum, add_rn( ths2.error, ths.third ) );
      return { rn.first, rn.second, rn.third, rn.fourth };
   }
   else {
      auto tp0 = two_prod( A[ 0 ], b_ );
      auto tp1 = two_prod( A[ 1 ], b_ );
      auto ts1 = two_sum( tp0.error, tp1.sum );
      auto tp2 = two_prod( A[ 2 ], b_ );

      auto ths = three_sum( ts1.error, tp1.error, tp2.sum );

      auto ths2 = three_sum2( ths.second, tp2.error, mul_rn( A[ 3 ], b_ ) );

      auto rn = renorm( tp0.sum, ts1.sum, ths.first, ths2.sum, add_rn( ths2.error, ths.third ) );
      return { rn.first, rn.second, rn.third, rn.fourth };
   }
}

/* quad-double * double-double */
/* a0 * b0                        0
        a0 * b1                   1
        a1 * b0                   2
             a1 * b1              3
             a2 * b0              4
                  a2 * b1         5
                  a3 * b0         6
                       a3 * b1    7 */
template< typename T >
__cuda_callable__
constexpr __tnl_inline__ Quad< T >
operator*( const Quad< T >& a, const Double< T >& b )
{
   const auto p0q0 = two_prod( a[ 0 ], b[ 0 ] );  // p0 = a0 * bhi

   const auto p1q1 = two_prod( a[ 0 ], b[ 1 ] );  // p1 = a0 * blo
   const auto p2q2 = two_prod( a[ 1 ], b[ 0 ] );  // p2 = a1 * bhi
   const auto p3q3 = two_prod( a[ 1 ], b[ 1 ] );  // p3 = a1 * blo
   const auto p4q4 = two_prod( a[ 2 ], b[ 0 ] );  // p4 = a2 * bhi

   const auto p1p2q0 = three_sum( p1q1.sum, p2q2.sum, p0q0.error );

   // Combine remaining lower-order terms
   const auto p2p3p4 = three_sum( p2q2.sum, p3q3.sum, p4q4.sum );
   const auto q1q2 = two_sum( p1q1.error, p2q2.error );
   const auto s0t0 = two_sum( p2p3p4.first, q1q2.sum );
   const auto s1t1 = two_sum( p3q3.error, q1q2.error );
   const auto s1_t0 = two_sum( s1t1.sum, s0t0.error );

   const auto p3q0s1 =
      three_sum( add_rn( add_rn( p3q3.error, p4q4.error ), add_rn( mul_rn( a[ 2 ], b[ 1 ] ), mul_rn( a[ 3 ], b[ 0 ] ) ) ),
                 p1p2q0.third,
                 s1_t0.sum );

   const auto ren = renorm( p0q0.sum,
                            p1p2q0.first,
                            s0t0.sum,
                            p3q0s1.first,
                            add_rn( p3q0s1.second, add_rn( s1t1.error, add_rn( s1_t0.error, p2p3p4.third ) ) ) );
   return { ren.first, ren.second, ren.third, ren.fourth };
}

template< typename T >
__cuda_callable__
constexpr __tnl_inline__ Quad< T >
operator*( const Double< T >& A, const Quad< T >& B )
{
   return B * A;
}

/* quad-double * quad-double */
/* a0 * b0                    0
        a0 * b1               1
        a1 * b0               2
             a0 * b2          3
             a1 * b1          4
             a2 * b0          5
                  a0 * b3     6
                  a1 * b2     7
                  a2 * b1     8
                  a3 * b0     9  */
template< typename T >
__cuda_callable__
constexpr __tnl_inline__ Quad< T >
Quad< T >::sloppy_mul( const Quad< T >& A, const Quad< T >& B )
{
   const auto tp0 = two_prod( A[ 0 ], B[ 0 ] );

   const auto tp1 = two_prod( A[ 0 ], B[ 1 ] );
   const auto tp2 = two_prod( A[ 1 ], B[ 0 ] );

   const auto tp3 = two_prod( A[ 0 ], B[ 2 ] );
   const auto tp4 = two_prod( A[ 1 ], B[ 1 ] );
   const auto tp5 = two_prod( A[ 2 ], B[ 0 ] );

   /* Start Accumulation */
   const auto thrs1 = three_sum( tp1.sum, tp2.sum, tp0.error );

   /* Six-Three Sum  of p2, q1, q2, p3, p4, p5. */
   const auto thrs2 = three_sum( thrs1.second, tp1.error, tp2.error );
   const auto thrs3 = three_sum( tp3.sum, tp4.sum, tp5.sum );
   /* compute (s0, s1, s2) = (p2, q1, q2) + (p3, p4, p5). */
   const auto ts0 = two_sum( thrs2.first, thrs3.first );
   const auto ts1 = two_sum( thrs2.second, thrs3.second );
   const auto ts2 = two_sum( ts1.sum, ts0.error );

   /* O(eps^3) order terms */
   //s1 = ts2.sum + A[0]*B[3] + A[1]*B[2] + A[2]*B[1] + A[3]*B[0] + q0 + q3 + q4 + q5;
   //s1 = add_rn( add_rn( add_rn( add_rn( add_rn( add_rn( add_rn( add_rn(ts2.sum, mul_rn(A[0],B[3])), mul_rn(A[1],B[2])),
   //mul_rn(A[2],B[1])), mul_rn(A[3],B[0])), q0), q3), q4), q5) ;
   const auto ren = renorm( tp0.sum,
                            thrs1.first,
                            ts0.sum,
                            add_rn( add_rn( add_rn( add_rn( add_rn( add_rn( add_rn( add_rn( ts2.sum, mul_rn( A[ 0 ], B[ 3 ] ) ),
                                                                                    mul_rn( A[ 1 ], B[ 2 ] ) ),
                                                                            mul_rn( A[ 2 ], B[ 1 ] ) ),
                                                                    mul_rn( A[ 3 ], B[ 0 ] ) ),
                                                            thrs1.third ),
                                                    tp3.error ),
                                            tp4.error ),
                                    tp5.error ),
                            add_rn( add_rn( thrs2.third, thrs3.third ), add_rn( ts2.error, ts1.error ) ) );

   return { ren.first, ren.second, ren.third, ren.fourth };
}
template< typename T >
__cuda_callable__
constexpr __tnl_inline__ Quad< T >
Quad< T >::ieee_mul( const Quad< T >& A, const Quad< T >& b )
{
   // First order
   const auto p0 = two_prod( A[ 0 ], b[ 0 ] );

   // Second order
   const auto p1 = two_prod( A[ 0 ], b[ 1 ] );
   const auto p2 = two_prod( A[ 1 ], b[ 0 ] );

   // Third order
   const auto p3 = two_prod( A[ 0 ], b[ 2 ] );
   const auto p4 = two_prod( A[ 1 ], b[ 1 ] );
   const auto p5 = two_prod( A[ 2 ], b[ 0 ] );

   // Start accumulation
   const auto s1 = three_sum( p1.sum, p2.sum, p0.error );

   // Six-Three Sum of p2, q1, q2, p3, p4, p5
   const auto s2 = three_sum( s1.second, p1.error, p2.error );
   const auto s3 = three_sum( p3.sum, p4.sum, p5.sum );

   // (s0, s1, s2) = (p2, q1, q2) + (p3, p4, p5)
   const auto ts0 = two_sum( s2.first, s3.first );
   const auto ts1 = two_sum( s2.second, s3.second );
   const auto ts1b = two_sum( ts1.sum, ts0.error );

   // Fourth order
   const auto p6 = two_prod( A[ 0 ], b[ 3 ] );
   const auto p7 = two_prod( A[ 1 ], b[ 2 ] );
   const auto p8 = two_prod( A[ 2 ], b[ 1 ] );
   const auto p9 = two_prod( A[ 3 ], b[ 0 ] );

   // Nine-Two-Sum
   const auto q0 = two_sum( s1.third, p3.error );
   const auto q1 = two_sum( p4.error, p5.error );
   const auto q2 = two_sum( p6.sum, p7.sum );
   const auto q3 = two_sum( p8.sum, p9.sum );

   const auto t0 = two_sum( q0.sum, q1.sum );
   const auto r0 = two_sum( q2.sum, q3.sum );
   const auto u0 = two_sum( t0.sum, r0.sum );
   const auto v0 = two_sum( u0.sum, ts1b.sum );

   auto ren = renorm( p0.sum,
                      s1.first,
                      ts0.sum,
                      v0.sum,
                      add_rn( add_rn( add_rn( add_rn( q0.error, add_rn( q1.error, t0.error ) ),
                                              add_rn( add_rn( q2.error, add_rn( q3.error, r0.error ) ), u0.error ) ),
                                      v0.error ),
                              add_rn( add_rn( mul_rn( A[ 1 ], b[ 3 ] ), mul_rn( A[ 2 ], b[ 2 ] ) ),
                                      add_rn( add_rn( mul_rn( A[ 3 ], b[ 1 ] ),
                                                      add_rn( p6.error, add_rn( p7.error, add_rn( p8.error, p9.error ) ) ) ),
                                              add_rn( add_rn( s2.third, s3.third ), add_rn( ts1.error, ts1b.error ) ) ) ) ) );
   return { ren.first, ren.second, ren.third, ren.fourth };
}

template< typename T, typename U, std::enable_if_t< std::is_arithmetic_v< U > || std::is_same_v< U, Quad< T > >, int > >
__cuda_callable__
constexpr Quad< T >
operator*( const U& b, const Quad< T >& A )
{
   return A * b;
}

template< typename T >
__cuda_callable__
constexpr Quad< T >
operator*( const Quad< T >& A, const Quad< T >& B )
{
#ifndef ARITHMETICS_IEEE_MUL
   return Quad< T >::sloppy_mul( A, B );
#else
   return Quad< T >::ieee_mul( A, B );
#endif
}

template< typename T >
template< typename U >
__cuda_callable__
constexpr __tnl_inline__ Quad< T >&
Quad< T >::operator*=( const U& a )
{
   *this = *this * a;
   return *this;
}

template< typename T >
__cuda_callable__
constexpr Quad< T >&
Quad< T >::operator*=( const Double< T >& A )
{
   *this = *this * A;
   return *this;
}

template< typename T >
__cuda_callable__
constexpr Quad< T >&
Quad< T >::operator*=( const Quad< T >& A )
{
   *this = *this * A;
   return *this;
}

// ------------- DIVISION ---------------
template< typename T, typename U, std::enable_if_t< std::is_arithmetic_v< U > || std::is_same_v< U, Quad< T > >, int > >
__cuda_callable__
constexpr Quad< T >
operator/( const Quad< T >& A, const U& b )
{
   if constexpr( std::is_same_v< U, double > && std::is_same_v< T, float > ) {
      return A / Quad< T >( b );
   }
   else if constexpr( std::is_same_v< U, float > && std::is_same_v< T, double > ) {
      const double b_ = static_cast< double >( b );

      const T q0 = A[ 0 ] / b_; /* approximate quotient */

      /* Compute the remainder  a - q0 *b_ */
      auto t0 = two_prod( q0, b_ );
      Quad< T > r = A - Double< T >( t0.sum, t0.error );

      /* Compute the first correction */
      const T q1 = r[ 0 ] / b_;
      t0 = two_prod( q1, b_ );
      r -= Double< T >( t0.sum, t0.error );

      /* Second correction to the quotient. */
      const T q2 = r[ 0 ] / b_;
      t0 = two_prod( q2, b_ );
      r -= Double< T >( t0.sum, t0.error );

      /* Final correction to the quotient. */
      const T q3 = r[ 0 ] / b_;

      auto ren = renorm( q0, q1, q2, q3 );
      return { ren.first, ren.second, ren.third, ren.fourth };
   }
   else {
      const T q0 = A[ 0 ] / b; /* approximate quotient */

      /* Compute the remainder  a - q0 * b */
      auto t0 = two_prod( q0, b );
      Quad< T > r = A - Double< T >( t0.sum, t0.error );

      /* Compute the first correction */
      const T q1 = r[ 0 ] / b;
      t0 = two_prod( q1, b );
      r -= Double< T >( t0.sum, t0.error );

      /* Second correction to the quotient. */
      const T q2 = r[ 0 ] / b;
      t0 = two_prod( q2, b );
      r -= Double< T >( t0.sum, t0.error );

      /* Final correction to the quotient. */
      const T q3 = r[ 0 ] / b;

      auto ren = renorm( q0, q1, q2, q3 );
      return { ren.first, ren.second, ren.third, ren.fourth };
   }
}

template< typename T >
__cuda_callable__
constexpr __tnl_inline__ Quad< T >
Quad< T >::sloppy_div( const Quad< T >& A, const Double< T >& B )
{
   const T q0 = A[ 0 ] / B[ 0 ];
   Quad< T > r = A - ( B * q0 );

   const T q1 = r[ 0 ] / B[ 0 ];
   r -= ( B * q1 );

   const T q2 = r[ 0 ] / B[ 0 ];
   r -= ( B * q2 );

   const T q3 = r[ 0 ] / B[ 0 ];

   auto ren = renorm( q0, q1, q2, q3 );

   return { ren.first, ren.second, ren.third, ren.fourth };
}

template< typename T >
__cuda_callable__
constexpr __tnl_inline__ Quad< T >
Quad< T >::ieee_div( const Quad< T >& A, const Double< T >& B )
{
   const T q0 = A[ 0 ] / B[ 0 ];
   Quad< T > r = A - ( B * q0 );

   const T q1 = r[ 0 ] / B[ 0 ];
   r -= ( B * q1 );

   const T q2 = r[ 0 ] / B[ 0 ];
   r -= ( B * q2 );

   const T q3 = r[ 0 ] / B[ 0 ];

   r -= ( B * q3 );
   const T q4 = r[ 0 ] / B[ 0 ];

   auto ren = renorm( q0, q1, q2, q3, q4 );

   return { ren.first, ren.second, ren.third, ren.fourth };
}

template< typename T >
__cuda_callable__
constexpr __tnl_inline__ Quad< T >
Quad< T >::sloppy_div( const Quad< T >& A, const Quad< T >& B )
{
   const T q0 = A[ 0 ] / B[ 0 ];
   Quad< T > r = A - ( B * q0 );

   const T q1 = r[ 0 ] / B[ 0 ];
   r -= ( B * q1 );

   const T q2 = r[ 0 ] / B[ 0 ];
   r -= ( B * q2 );

   const T q3 = r[ 0 ] / B[ 0 ];

   auto ren = renorm( q0, q1, q2, q3 );

   return { ren.first, ren.second, ren.third, ren.fourth };
}

template< typename T >
__cuda_callable__
constexpr __tnl_inline__ Quad< T >
Quad< T >::ieee_div( const Quad< T >& A, const Quad< T >& B )
{
   const T q0 = A[ 0 ] / B[ 0 ];
   Quad< T > r = A - ( B * q0 );

   const T q1 = r[ 0 ] / B[ 0 ];
   r -= ( B * q1 );

   const T q2 = r[ 0 ] / B[ 0 ];
   r -= ( B * q2 );

   const T q3 = r[ 0 ] / B[ 0 ];

   r -= ( B * q3 );
   const T q4 = r[ 0 ] / B[ 0 ];

   auto ren = renorm( q0, q1, q2, q3, q4 );

   return { ren.first, ren.second, ren.third, ren.fourth };
}

template< typename T, typename U, std::enable_if_t< std::is_arithmetic_v< U > || std::is_same_v< U, Quad< T > >, int > >
__cuda_callable__
constexpr Quad< T >
operator/( const U& b, const Quad< T >& A )
{
   return Quad< T >( b ) / A;
}

template< typename T >
__cuda_callable__
constexpr Quad< T >
operator/( const Quad< T >& A, const Double< T >& B )
{
   if constexpr( std::is_same_v< T, float > ) {
      return Quad< T >::ieee_div( A, B );
   }
#ifndef ARITHMETICS_IEEE_DIV
   return Quad< T >::sloppy_div( A, B );
#else
   return Quad< T >::ieee_div( A, B );
#endif
}

template< typename T >
__cuda_callable__
constexpr Quad< T >
operator/( const Double< T >& A, const Quad< T >& B )
{
   return Quad< T >( A ) / B;
}

template< typename T >
__cuda_callable__
constexpr Quad< T >
operator/( const Quad< T >& A, const Quad< T >& B )
{
#ifndef ARITHMETICS_IEEE_DIV
   return Quad< T >::sloppy_div( A, B );
#else
   return Quad< T >::ieee_div( A, B );
#endif
}

template< typename T >
template< typename U >
__cuda_callable__
constexpr Quad< T >&
Quad< T >::operator/=( const U& a )
{
   *this = *this / a;
   return *this;
}

template< typename T >
__cuda_callable__
constexpr Quad< T >&
Quad< T >::operator/=( const Double< T >& A )
{
   *this = *this / A;
   return *this;
}

template< typename T >
__cuda_callable__
constexpr Quad< T >&
Quad< T >::operator/=( const Quad< T >& A )
{
   *this = *this / A;
   return *this;
}

//------------CHECK_FUNCTIONS-------------
template< typename T >
__cuda_callable__
constexpr __tnl_inline__ bool
Quad< T >::is_inf() const
{
   return std::isinf( this->data[ 0 ] ) || std::isinf( this->data[ 1 ] ) || std::isinf( this->data[ 2 ] )
       || std::isinf( this->data[ 3 ] );
}

/*
template< class T >
bool
Quad< T >::operator==( const Quad< T >& rhs ) const
{
  if( data[ 0 ] == rhs[ 0 ] && data[ 1 ] == rhs[ 1 ] && data[ 2 ] == rhs[ 2 ] && data[ 3 ] == rhs[ 3 ] ) {
     return true;
  }
  return false;
}

template< class T >
bool
Quad< T >::operator!=( const Quad< T >& rhs ) const
{
  return ! ( *this == rhs );
}

template< class T >
bool
Quad< T >::operator<( const Quad< T >& rhs ) const
{
  Quad< T > qd( *this );
  qd -= rhs;
  if( qd[ 0 ] < 0. ) {
     return true;
  }
  return false;
}

template< class T >
bool
Quad< T >::operator>( const Quad< T >& rhs ) const
{
  Quad< T > qd( *this );
  qd -= rhs;
  if( qd[ 0 ] > 0. ) {
     return true;
  }
  return false;
}

template< class T >
bool
Quad< T >::operator>=( const Quad< T >& rhs ) const
{
  Quad< T > qd( *this );
  qd -= rhs;
  if( qd[ 0 ] >= 0. ) {
     return true;
  }
  return false;
}

template< class T >
bool
Quad< T >::operator<=( const Quad< T >& rhs ) const
{
  Quad< T > qd( *this );
  qd -= rhs;
  if( qd[ 0 ] <= 0. ) {
     return true;
  }
  return false;
}

template< class T >
Quad< T >::operator T() const
{
  return data[ 0 ];
}

template< typename T >
Quad< T >
operator+( const T& v1, const Quad< T >& v2 )
{
  Quad< T > qd( v1 );
  qd += v2;
  return qd;
}

template< typename T >
Quad< T >
operator-( const T& v1, const Quad< T >& v2 )
{
  Quad< T > qd( v1 );
  qd -= v2;
  return qd;
}

template< typename T >
Quad< T >
operator*( const T& v1, const Quad< T >& v2 )
{
  Quad< T > qd( v1 );
  qd *= v2;
  return qd;
}

template< typename T >
Quad< T >
operator/( const T& v1, const Quad< T >& v2 )
{
  Quad< T > qd( v1 );
  qd /= v2;
  return qd;
}

template< typename T >
Quad< T >
abs( const Quad< T >& value )
{
  Quad< T > qd( value );
  if( value[ 0 ] < 0 ) {
     qd = -qd;
  }
  return qd;
}

template< typename T >
Quad< T >
sqrt( const Quad< T >& value )
{
  Quad< T > qd( value );
  Quad< T > x( 1 / sqrt( (T) qd ) );
  Quad< T > step;
  // TODO zjednodušit dělení 2
  step = x * ( 1. - qd * x * x );
  step[ 0 ] /= 2;
  step[ 1 ] /= 2;
  step[ 2 ] /= 2;
  step[ 3 ] /= 2;
  x += step;
  step = x * ( 1. - qd * x * x );
  step[ 0 ] /= 2;
  step[ 1 ] /= 2;
  step[ 2 ] /= 2;
  step[ 3 ] /= 2;
  x += step;
  step = x * ( 1. - qd * x * x );
  step[ 0 ] /= 2;
  step[ 1 ] /= 2;
  step[ 2 ] /= 2;
  step[ 3 ] /= 2;
  x += step;
  qd *= x;
  return qd;
}

template< typename T >
void
threeThreeSum( T i0, T i1, T i2, T* o0, T* o1, T* o2 )
{
  twoSum( i0, i1, &i1, &i0 );  // 1
  twoSum( i1, i2, o0, &i1 );   // 2
  twoSum( i0, i1, o1, o2 );    // 3
}

template< typename T >
void
threeTwoSum( T i0, T i1, T i2, T* o0, T* o1 )
{
  twoSum( i0, i1, &i1, &i0 );  // 1
  twoSum( i1, i2, o0, &i1 );   // 2
  *o1 = i1 + i0;               // 3
}

template< typename T >
void
fourTwoSum( T i0, T i1, T i2, T i3, T* o0, T* o1 )
{
  twoSum( i0, i2, &i0, &i2 );       // 1
  twoSum( i1, i3, &i1, &i3 );       // 2
  i2 += i1;                         // 3
  quickTwoSum( i0, i2, &i0, &i2 );  // 4
  i3 += i2;                         // 5
  quickTwoSum( i0, i3, o0, o1 );    // 6
}

template< typename T >
void
sixThreeSum( T i0, T i1, T i2, T i3, T i4, T i5, T* o0, T* o1, T* o2 )
{
  threeThreeSum( i0, i1, i2, &i2, &i0, &i1 );  // 1
  threeThreeSum( i3, i4, i5, &i5, &i3, &i4 );  // 2
  twoSum( i2, i5, o0, &i5 );                   // 3
  twoSum( i0, i3, &i0, &i3 );                  // 4
  twoSum( i0, i5, o1, &i5 );                   // 5
  *o2 = i1 + i4 + i3 + i5;                     // 6
}

template< typename T >
void
sixTwoSum( T i0, T i1, T i2, T i3, T i4, T i5, T* o0, T* o1 )
{
  threeTwoSum( i0, i1, i2, &i1, &i0 );  // 1
  threeTwoSum( i3, i4, i5, &i4, &i3 );  // 2
  twoSum( i1, i4, o0, &i1 );            // 3
  *o1 = i0 + i3 + i1;                   // 4
}

template< typename T >
void
nineTwoSum( T i0, T i1, T i2, T i3, T i4, T i5, T i6, T i7, T i8, T* o0, T* o1 )
{
  twoSum( i5, i6, &i5, &i6 );              // 1
  twoSum( i4, i7, &i4, &i7 );              // 2
  twoSum( i1, i2, &i1, &i2 );              // 3
  twoSum( i0, i3, &i0, &i3 );              // 4
  fourTwoSum( i4, i7, i5, i6, &i4, &i7 );  // 5
  fourTwoSum( i0, i3, i1, i2, &i0, &i3 );  // 6
  fourTwoSum( i0, i3, i4, i7, &i0, &i3 );  // 7
  threeTwoSum( i3, i0, i8, o0, o1 );       // 8
}

template< typename T >
void
doubleAccumulate( T i0, T i1, T i2, T* o0, T* o1, T* o2 )
{
  twoSum( i1, i2, o0, o2 );
  twoSum( i0, *o0, o0, o1 );
  if( *o1 == 0 ) {
     *o1 = *o0;
     *o0 = 0;
  }
  if( *o2 == 0 ) {
     *o2 = *o1;
     *o1 = *o0;
     *o0 = 0;
  }
}

template< typename T >
void
quickTwoSum( T a, T b, T* s, T* e )
{
  *s = a + b;
  *e = b - ( *s - a );
}

template< typename T >
void
twoSum( T a, T b, T* s, T* e )
{
  *s = a + b;
  T v = *s - a;
  *e = ( a - ( *s - v ) ) + ( b - v );
}

template< typename T >
void
split( T a, T* a_hi, T* a_lo )
{
  T t = 134217729 * a;
  *a_hi = t - ( t - a );
  *a_lo = a - *a_hi;
}

template< typename T >
void
twoProd( T a, T b, T* p, T* e )
{
  *p = a * b;
  T a_hi, a_lo, b_hi, b_lo;
  split( a, &a_hi, &a_lo );
  split( b, &b_hi, &b_lo );
  *e = ( ( a_hi * b_hi - *p ) + a_hi * b_lo + a_lo * b_hi ) + a_lo * b_lo;
}

template< typename T >
void
renormalize( T* a, T* b )
{
  T s;
  T t[ 5 ];
  int k = 0;
  T e;
  quickTwoSum( a[ 3 ], a[ 4 ], &s, t + 4 );
  quickTwoSum( a[ 2 ], s, &s, t + 3 );
  quickTwoSum( a[ 1 ], s, &s, t + 2 );
  quickTwoSum( a[ 0 ], s, t, t + 1 );
  s = *t;
  int i;
  zeroQuad( b );
  for( i = 1; i < 5; i++ ) {
     quickTwoSum( s, t[ i ], &s, &e );
     if( s != 0 ) {
        b[ k ] = s;
        s = e;
        k++;
     }
  }
}

template< typename T >
void
doublePlusQuad( T b, const T* a, T* s )
{
  T m[ 5 ];
  T e = b;
  int i;
  for( i = 0; i < 4; i++ ) {
     twoSum( e, a[ i ], m + i, &e );
  }
  m[ 4 ] = e;
  renormalize( m, s );
}

template< typename T >
void
doubleTimesQuad( T b, const T* a, T* s )
{
  T m[ 7 ];
  twoProd( b, a[ 0 ], m, m + 1 );                                // 1
  twoProd( b, a[ 1 ], m + 2, m + 3 );                            // 2
  twoSum( m[ 1 ], m[ 2 ], m + 1, m + 2 );                        // 3
  twoProd( b, a[ 2 ], m + 4, m + 5 );                            // 4
  threeThreeSum( m[ 4 ], m[ 3 ], m[ 2 ], m + 2, m + 3, m + 4 );  // 5
  m[ 6 ] = b * a[ 3 ];                                           // 6
  threeTwoSum( m[ 6 ], m[ 5 ], m[ 3 ], m + 3, m + 5 );           // 7
  m[ 4 ] += m[ 5 ];                                              // 8
  renormalize( m, s );
}

template< typename T >
void
quadDivQuad( const T* a, T b, T* s )
{
  // double b1[] = {b, 0, 0, 0};
  // quadDiv(a, b1, s);
  T m[ 13 ];
  int i;  // ten půjde odstranit
  m[ 5 ] = a[ 0 ];
  m[ 6 ] = a[ 1 ];
  m[ 7 ] = a[ 2 ];
  m[ 8 ] = a[ 3 ];
  m[ 11 ] = 0;
  m[ 12 ] = 0;
  for( i = 0; i < 5; i++ ) {
     m[ i ] = m[ 5 ] / b;
     twoProd( -m[ i ], b, m + 9, m + 10 );
     // doubleTimesQuad(-m[i], b, m + 9);
     quadAddAccurate( m + 5, m + 9, m + 5 );
  }
  renormalize( m, s );
}

template< typename T >
void
quadAdd( const T* a, const T* b, T* s )
{
  T m[ 8 ];
  twoSum( a[ 0 ], b[ 0 ], m, m + 1 );      // 1
  twoSum( a[ 1 ], b[ 1 ], m + 2, m + 3 );  // 2
  twoSum( m[ 2 ], m[ 1 ], m + 1, m + 2 );  // 3
  twoSum( a[ 2 ], b[ 2 ], m + 4, m + 5 );  // 4
  // blok 1							   5
  threeThreeSum( m[ 4 ], m[ 3 ], m[ 2 ], m + 2, m + 3, m + 4 );
  twoSum( a[ 3 ], b[ 3 ], m + 6, m + 7 );  // 6
  // blok 2							   7
  threeTwoSum( m[ 6 ], m[ 5 ], m[ 3 ], m + 3, m + 5 );
  m[ 4 ] += m[ 5 ] + m[ 7 ];  // 8
  renormalize( m, s );
}

template< typename T >
void
quadAddAccurate( const T* a, const T* b, T* s )
{
  T m[ 11 ];
  int i = 0;
  int j = 0;
  int k = 0;
  for( ; i < 4 && j < 4; k++ ) {
     if( ABS( a[ i ] ) > ABS( b[ j ] ) ) {
        m[ k ] = a[ i ];
        i++;
     }
     else {
        m[ k ] = b[ j ];
        j++;
     }
  }
  for( ; i < 4; i++ ) {
     m[ k ] = a[ i ];
     k++;
  }
  for( ; j < 4; j++ ) {
     m[ k ] = b[ j ];
     k++;
  }
  m[ 9 ] = 0.;
  m[ 10 ] = 0.;
  k = 0;
  for( i = 0; k < 4 && i < 8; i++ ) {
     doubleAccumulate( m[ 9 ], m[ 10 ], m[ i ], m + 8, m + 9, m + 10 );
     if( m[ 8 ] != 0 ) {
        m[ k ] = m[ 8 ];
        k++;
     }
  }
  m[ k ] = m[ 9 ];
  m[ k + 1 ] = m[ 10 ];
  for( i = k + 2; i < 5; i++ ) {
     m[ i ] = 0;
  }
  renormalize( m, s );
}

template< typename T >
void
quadMul( const T* a, const T* b, T* s )
{
  T m[ 20 ];
  twoProd( a[ 0 ], b[ 0 ], m, m + 1 );                                                                             // 1
  twoProd( a[ 0 ], b[ 1 ], m + 2, m + 3 );                                                                         // 2
  twoProd( a[ 1 ], b[ 0 ], m + 4, m + 5 );                                                                         // 3
  threeThreeSum( m[ 1 ], m[ 2 ], m[ 4 ], m + 1, m + 2, m + 4 );                                                    // 4
  twoProd( a[ 0 ], b[ 2 ], m + 6, m + 7 );                                                                         // 5
  twoProd( a[ 1 ], b[ 1 ], m + 8, m + 9 );                                                                         // 6
  twoProd( a[ 2 ], b[ 0 ], m + 10, m + 11 );                                                                       // 7
  sixThreeSum( m[ 2 ], m[ 3 ], m[ 5 ], m[ 6 ], m[ 8 ], m[ 10 ], m + 2, m + 3, m + 5 );                             // 8
  twoProd( a[ 0 ], b[ 3 ], m + 12, m + 13 );                                                                       // 9
  twoProd( a[ 1 ], b[ 2 ], m + 14, m + 15 );                                                                       // 10
  twoProd( a[ 2 ], b[ 1 ], m + 16, m + 17 );                                                                       // 11
  twoProd( a[ 3 ], b[ 0 ], m + 18, m + 19 );                                                                       // 12
  nineTwoSum( m[ 4 ], m[ 3 ], m[ 7 ], m[ 9 ], m[ 11 ], m[ 12 ], m[ 14 ], m[ 16 ], m[ 18 ], m + 3, m + 4 );         // 13
  m[ 4 ] += m[ 5 ] + m[ 13 ] + m[ 15 ] + m[ 17 ] + m[ 19 ] + a[ 1 ] * b[ 3 ] + a[ 2 ] * b[ 2 ] + a[ 3 ] * b[ 1 ];  // 14
  renormalize( m, s );
}

template< typename T >
void
quadMulQuick( const T* a, const T* b, T* s )
{
  T m[ 12 ];
  twoProd( a[ 0 ], b[ 0 ], m, m + 1 );                                                                                   // 1
  twoProd( a[ 0 ], b[ 1 ], m + 2, m + 3 );                                                                               // 2
  twoProd( a[ 1 ], b[ 0 ], m + 4, m + 5 );                                                                               // 3
  threeThreeSum( m[ 1 ], m[ 2 ], m[ 4 ], m + 1, m + 2, m + 4 );                                                          // 4
  twoProd( a[ 0 ], b[ 2 ], m + 6, m + 7 );                                                                               // 5
  twoProd( a[ 1 ], b[ 1 ], m + 8, m + 9 );                                                                               // 6
  twoProd( a[ 2 ], b[ 0 ], m + 10, m + 11 );                                                                             // 7
  sixTwoSum( m[ 2 ], m[ 3 ], m[ 5 ], m[ 6 ], m[ 8 ], m[ 10 ], m + 2, m + 3 );                                            // 8
  m[ 3 ] += m[ 4 ] + m[ 7 ] + m[ 9 ] + m[ 11 ] + a[ 0 ] * b[ 3 ] + a[ 1 ] * b[ 2 ] + a[ 2 ] * b[ 1 ] + a[ 3 ] * b[ 0 ];  // 9
  m[ 4 ] = 0;                                                                                                            // 10
  renormalize( m, s );
}

template< typename T >
void
quadDiv( const T* a, const T* b, T* s )
{
  T m[ 13 ];
  // double n[4];
  // double k[4];
  int i;  // ten půjde odstranit
  m[ 5 ] = a[ 0 ];
  m[ 6 ] = a[ 1 ];
  m[ 7 ] = a[ 2 ];
  m[ 8 ] = a[ 3 ];
  for( i = 0; i < 5; i++ ) {
     m[ i ] = m[ 5 ] / b[ 0 ];
     doubleTimesQuad( -m[ i ], b, m + 9 );
     quadAddAccurate( m + 5, m + 9, m + 5 );
  }
  renormalize( m, s );
}

template< typename T >
void
zeroQuad( T* a )
{
  a[ 0 ] = 0;
  a[ 1 ] = 0;
  a[ 2 ] = 0;
  a[ 3 ] = 0;
}

template< typename T >
void
printQuad( T* a )
{
  printf( "%.15le + %.15le + %.15le + %.15le\n", a[ 0 ], a[ 1 ], a[ 2 ], a[ 3 ] );
}
*/
}  // namespace TNL::Arithmetics
#endif
