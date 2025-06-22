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

#include <sys/stat.h>

#define ABS( n ) ( ( n ) > 0 ? ( n ) : -( n ) )

namespace TNL::Arithmetics {
template< typename T >
__cuda_callable__
constexpr Quad< T >::Quad( T hh, T hl, T lh, T ll )
: data{ hh, hl, lh, ll }
{
   /*data[ 0 ] = hh;
   data[ 1 ] = hl;
   data[ 2 ] = lh;
   data[ 3 ] = ll;*/
}

template< class T >
__cuda_callable__
constexpr Quad< T >::Quad( const int& value )
: data{ static_cast< T >( value ), static_cast< T >( 0.0 ), static_cast< T >( 0.0 ), static_cast< T >( 0.0 ) }
{
   /*data[ 0 ] = static_cast< T >( value );
   data[ 1 ] = 0.f;
   data[ 2 ] = 0.f;
   data[ 3 ] = 0.f;*/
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
      float error = rhs - (double) sp.sum - (double) sp.error;
      auto ren = renorm( sp.sum, sp.error, error, 0.f );
      data[ 0 ] = ren.first;
      data[ 1 ] = ren.second;
      data[ 2 ] = ren.third;
      data[ 3 ] = ren.fourth;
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

/*const auto sp1 = split< double, float >( Other[ 0 ] );
      const auto sp2 = split< double, float >( Other[ 1 ] );
      const float esp1 = static_cast< float >( Other[0] - static_cast<double>(sp1.sum) - static_cast<double>(sp1.error) );
      const auto res = renorm( sp1.sum, sp1.error, esp1, sp2.sum, sp2.error);*/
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
      const auto sp1 = split< double, float >( Other[ 0 ] );
      const auto sp2 = split< double, float >( Other[ 1 ] );
      const float esp1 =
         static_cast< float >( Other[ 0 ] - static_cast< double >( sp1.sum ) - static_cast< double >( sp1.error ) );
      const auto res = renorm( sp1.sum, sp1.error, esp1, sp2.sum, sp2.error );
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

template< typename T >
template< typename U >
__cuda_callable__
constexpr Quad< T >&
Quad< T >::operator=( const Quad< U >& Other )
{
   *this = Quad< T >( Other );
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
constexpr Quad< T >::operator float() const
{
   return static_cast<float>(data[ 0 ]);
}

template< typename T >
__cuda_callable__
constexpr Quad< T >::operator double() const
{
   if constexpr (std::is_same_v<T, float>) {
      return (static_cast<double>(data[ 0 ]) + static_cast<double>(data[ 1 ]) + static_cast<double>(data[ 2 ]));
   }
   return (data[ 0 ]);
}


//--------------ADDS-------------
template< typename T >
__cuda_callable__
constexpr Quad< T >
Quad< T >::ieee_add( const Quad< T >& a, const Quad< T >& b )
{
   int i, j, k;
   i = j = k = 0;

   rne< T > uv;
   trne< T > ts;
   qrne< T > x = { static_cast< T >( 0.0 ), static_cast< T >( 0.0 ), static_cast< T >( 0.0 ), static_cast< T >( 0.0 ) };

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
constexpr Quad< T >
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

template< typename T, typename U, std::enable_if_t< std::is_arithmetic_v< U >, int > >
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
#ifdef DEBUG_ARTH
      printf( "Quad<T> + T is used.\n" );
      printf( "Renorm - %.18e, %.18e, %.18e, %.18e, %.18e \n", qts1.sum, qts2.sum, qts3.sum, qts4.sum, qts4.error );
#endif
      return { r.first, r.second, r.third, r.fourth };
   }
}

template< typename T >
__cuda_callable__
constexpr Quad< T >
operator+( const Quad< T >& A, const Double< T >& B )
{
   const auto s0t0 = two_sum( A[ 0 ], B[ 0 ] );
   const auto s1t1 = two_sum( A[ 1 ], B[ 1 ] );
   const auto s1t0 = two_sum( s1t1.sum, s0t0.error );
   const auto s2t0t1 = three_sum( A[ 2 ], s1t0.error, s1t1.error );
   const auto s3t0 = two_sum( s2t0t1.second, A[ 3 ] );
   const auto ren = renorm( s0t0.sum, s1t0.sum, s2t0t1.first, s3t0.sum, add_rn( s2t0t1.third, s3t0.error ) );
   return { ren.first, ren.second, ren.third, ren.fourth };
}

template< typename T >
__cuda_callable__
constexpr Quad< T >
operator+( const Double< T >& A, const Quad< T >& B )
{
   return B + A;
}

template< typename T, typename U, std::enable_if_t< std::is_arithmetic_v< U >, int > >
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
constexpr Quad< T >&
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
//UNARY MINUS
template< typename T >
__cuda_callable__
constexpr Quad< T >
Quad< T >::operator+() const
{
   return *this;
}
//INCREMENT/DECREMENT OPERATORS
template< typename T >
__cuda_callable__
constexpr Quad< T >&
Quad< T >::operator++()
{
   *this += Quad( 1 );
   return *this;
}


template< typename T >
__cuda_callable__
constexpr Quad< T >&
Quad< T >::operator++(int)
{
   Quad< T > temp = *this;
   ++(*this);
   return *this;
}


template< typename T >
__cuda_callable__
constexpr Quad< T >&
Quad< T >::operator--()
{
   *this -= Quad( 1 );
   return *this;
}


template< typename T >
__cuda_callable__
constexpr Quad< T >&
Quad< T >::operator--(int)
{
   Quad< T > temp = *this;
   --(*this);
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
template< typename T, typename U, std::enable_if_t< std::is_arithmetic_v< U >, int > >
__cuda_callable__
constexpr Quad< T >
operator-( const Quad< T >& A, const U& b )
{
   return A + ( -b );
}

template< typename T, typename U, std::enable_if_t< std::is_arithmetic_v< U >, int > >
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
   return ( *this ) += ( -a );
}

template< typename T >
__cuda_callable__
constexpr Quad< T >&
Quad< T >::operator-=( const Double< T >& a )
{
   return ( *this ) += ( -a );
}

template< typename T >
__cuda_callable__
constexpr Quad< T >&
Quad< T >::operator-=( const Quad< T >& A )
{
   return ( *this ) += ( -A );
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

template< typename T, typename U, std::enable_if_t< std::is_arithmetic_v< U >, int > >
__cuda_callable__
constexpr Quad< T >
operator*( const Quad< T >& A, const U& b_ )
{
   if constexpr( std::is_same_v< U, double > && std::is_same_v< T, float > ) {
      return A * Quad< T >( b_ );
   }
   else if constexpr( std::is_same_v< U, T >  ){

      auto tp0 = two_prod( A[ 0 ], b_ );
      auto tp1 = two_prod( A[ 1 ], b_ );
      auto ts1 = two_sum( tp0.error, tp1.sum );
      auto tp2 = two_prod( A[ 2 ], b_ );

      auto ths = three_sum( ts1.error, tp1.error, tp2.sum );

      const T A3b = mul_rn( A[ 3 ], b_ );
      auto ths2 = three_sum2( ths.second, tp2.error, A3b );

      const T temp = add_rn( ths2.error, ths.third );
      auto rn = renorm( tp0.sum, ts1.sum, ths.first, ths2.sum, temp );
      return { rn.first, rn.second, rn.third, rn.fourth };

   }
   else {
      T b = static_cast< T >( b_ );
      auto tp0 = two_prod( A[ 0 ], b );
      auto tp1 = two_prod( A[ 1 ], b );
      auto ts1 = two_sum( tp0.error, tp1.sum );
      auto tp2 = two_prod( A[ 2 ], b );

      auto ths = three_sum( ts1.error, tp1.error, tp2.sum );
      const T A3b = mul_rn( A[ 3 ], b );
      auto ths2 = three_sum2( ths.second, tp2.error, A3b );

      const T temp = add_rn( ths2.error, ths.third );
      auto rn = renorm( tp0.sum, ts1.sum, ths.first, ths2.sum, temp );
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
constexpr Quad< T >
operator*( const Quad< T >& a, const Double< T >& b )
{
   const auto p0q0 = two_prod( a[ 0 ], b[ 0 ] );  // p0 = a0 * bhi

   const auto p1q1 = two_prod( a[ 0 ], b[ 1 ] );  // p1 = a0 * blo
   const auto p2q2 = two_prod( a[ 1 ], b[ 0 ] );  // p2 = a1 * bhi
   const auto p3q3 = two_prod( a[ 1 ], b[ 1 ] );  // p3 = a1 * blo
   const auto p4q4 = two_prod( a[ 2 ], b[ 0 ] );  // p4 = a2 * bhi

   const auto p1p2q0 = three_sum( p1q1.sum, p2q2.sum, p0q0.error );

   // Combine remaining lower-order terms
   const auto p2p3p4 = three_sum( p1p2q0.second, p3q3.sum, p4q4.sum );
   const auto q1q2 = two_sum( p1q1.error, p2q2.error );
   const auto s0t0 = two_sum( p2p3p4.first, q1q2.sum );     //p2,q1
   const auto s1t1 = two_sum( p2p3p4.second, q1q2.error );  //p3,q2
   const auto s1t0 = two_sum( s1t1.sum, s0t0.error );       //s1,t0

   const auto p3q0s1 =  //mistake in the original library
      three_sum(
         add_rn( add_rn( add_rn( p3q3.error, p4q4.error ), add_rn( mul_rn( a[ 2 ], b[ 1 ] ), mul_rn( a[ 3 ], b[ 0 ] ) ) ),
                 mul_rn( a[ 3 ], b[ 1 ] ) ),
         p1p2q0.third,
         s1t0.sum );

   const auto ren = renorm( p0q0.sum,
                            p1p2q0.first,
                            s0t0.sum,
                            p3q0s1.first,
                            add_rn( p3q0s1.second, add_rn( s1t1.error, add_rn( s1t0.error, p2p3p4.third ) ) ) );
   return { ren.first, ren.second, ren.third, ren.fourth };
}

template< typename T >
__cuda_callable__
constexpr Quad< T >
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
constexpr Quad< T >
Quad< T >::sloppy_mul( const Quad< T >& A, const Quad< T >& B )
{
   const auto p0q0 = two_prod( A[ 0 ], B[ 0 ] );

   const auto p1q1 = two_prod( A[ 0 ], B[ 1 ] );
   const auto p2q2 = two_prod( A[ 1 ], B[ 0 ] );

   const auto p3q3 = two_prod( A[ 0 ], B[ 2 ] );
   const auto p4q4 = two_prod( A[ 1 ], B[ 1 ] );
   const auto p5q5 = two_prod( A[ 2 ], B[ 0 ] );

   /* Start Accumulation */
   const auto p1p2q0 = three_sum( p1q1.sum, p2q2.sum, p0q0.error );

   /* Six-Three Sum  of p2, q1, q2, p3, p4, p5. */
   const auto p2q1q2 = three_sum( p1p2q0.second, p1q1.error, p2q2.error );
   const auto p3p4p5 = three_sum( p3q3.sum, p4q4.sum, p5q5.sum );
   /* compute (s0, s1, s2) = (p2, q1, q2) + (p3, p4, p5). */
   const auto s0t0 = two_sum( p2q1q2.first, p3p4p5.first );
   const auto s1t1 = two_sum( p2q1q2.second, p3p4p5.second );
   auto s1t0 = two_sum( s1t1.sum, s0t0.error );

   /* O(eps^3) order terms */
   //s1 = ts2.sum + A[0]*B[3] + A[1]*B[2] + A[2]*B[1] + A[3]*B[0] + q0 + q3 + q4 + q5;
   //s1 = add_rn( add_rn( add_rn( add_rn( add_rn( add_rn( add_rn( add_rn(ts2.sum, mul_rn(A[0],B[3])), mul_rn(A[1],B[2])),
   //mul_rn(A[2],B[1])), mul_rn(A[3],B[0])), q0), q3), q4), q5) ;

   /*  const auto term1 = mul_rn( A[ 0 ], B[ 3 ] ); //TODO look into this
     const auto term2 = mul_rn( A[ 1 ], B[ 2 ] );
     const auto term3 = mul_rn( A[ 2 ], B[ 1 ] );
     const auto term4 = mul_rn( A[ 3 ], B[ 0 ] );

     const auto q_sum = add_rn( add_rn( add_rn( p1p2q0.third, p3q3.error ), p4q4.error ), p5q5.error );
     const auto prod_sum = add_rn( add_rn( add_rn( term1, term2 ), term3 ), term4 );

     const auto correction = add_rn( prod_sum, q_sum );
     const auto s1 = add_rn( s1t0.sum, correction );*/
   const T s2 = add_rn( p3p4p5.third, p2q1q2.third );
   const T temp = add_rn( s1t0.error, s1t1.error );
   s1t0.sum += A[ 0 ] * B[ 3 ] + A[ 1 ] * B[ 2 ] + A[ 2 ] * B[ 1 ] + A[ 3 ] * B[ 0 ] + p1p2q0.third + p3q3.error + p4q4.error
             + p5q5.error;
#ifdef DEBUG_ARTH
   printf( "renorm - %.18e, %.18e, %.18e, %.18e, %.18e \n",
           p0q0.sum,
           p1p2q0.first,
           s0t0.sum,
           s1t0.sum,
           add_rn( add_rn( add_rn( p3p4p5.third, p2q1q2.third ), s1t0.error ), s1t1.error ) );
   printf( "Before renorm - s1 = %.18e, a0b3 = %.18e, a1b2 = %.18e, a2b1 = %.18e, a3b0 = %.18e, q0 = %.18e, q3 = %.18e, q4 = "
           "%.18e, q5 =  %.18e;  \n",
           s1t0.sum,
           mul_rn( A[ 0 ], B[ 3 ] ),
           mul_rn( A[ 1 ], B[ 2 ] ),
           mul_rn( A[ 2 ], B[ 1 ] ),
           mul_rn( A[ 3 ], B[ 0 ] ),
           p1p2q0.third,
           p3q3.error,
           p4q4.error,
           p5q5.error );
#endif
   const auto ren = renorm( p0q0.sum, p1p2q0.first, s0t0.sum, s1t0.sum, add_rn( s2, temp ) );

   return { ren.first, ren.second, ren.third, ren.fourth };
}
template< typename T >
__cuda_callable__
constexpr Quad< T >
Quad< T >::ieee_mul( const Quad< T >& A, const Quad< T >& b )
{
   // First order
   const auto p0q0 = two_prod( A[ 0 ], b[ 0 ] );

   // Second order
   const auto p1q1 = two_prod( A[ 0 ], b[ 1 ] );
   const auto p2q2 = two_prod( A[ 1 ], b[ 0 ] );

   // Third order
   const auto p3q3 = two_prod( A[ 0 ], b[ 2 ] );
   const auto p4q4 = two_prod( A[ 1 ], b[ 1 ] );
   const auto p5q5 = two_prod( A[ 2 ], b[ 0 ] );

   // Start accumulation
   const auto p1p2q0 = three_sum( p1q1.sum, p2q2.sum, p0q0.error );

   // Six-Three Sum of p2, q1, q2, p3, p4, p5
   const auto p2q1q2 = three_sum( p1p2q0.second, p1q1.error, p2q2.error );
   const auto p3p4p5 = three_sum( p3q3.sum, p4q4.sum, p5q5.sum );

   // (s0, s1, s2) = (p2, q1, q2) + (p3, p4, p5)
   const auto s0t0 = two_sum( p2q1q2.first, p3p4p5.first );
   const auto s1t1 = two_sum( p2q1q2.second, p3p4p5.second );

   T s2 = add_rn( p2q1q2.third, p3p4p5.third );
   const T temp = add_rn( s0t0.error, s1t1.error );
   s2 = add_rn( s2, temp );

   const auto s1t0 = two_sum( s1t1.sum, s0t0.error );

   // Fourth order
   const auto p6q6 = two_prod( A[ 0 ], b[ 3 ] );
   const auto p7q7 = two_prod( A[ 1 ], b[ 2 ] );
   const auto p8q8 = two_prod( A[ 2 ], b[ 1 ] );
   const auto p9q9 = two_prod( A[ 3 ], b[ 0 ] );

   // Nine-Two-Sum
   const auto q0q3 = two_sum( p1p2q0.third, p3q3.error );
   const auto q4q5 = two_sum( p4q4.error, p5q5.error );
   const auto p6p7 = two_sum( p6q6.sum, p7q7.sum );
   const auto p8p9 = two_sum( p8q8.sum, p9q9.sum );

   auto t0t1 = two_sum( q0q3.sum, q4q5.sum );
   const T temp2 = add_rn( q0q3.error, q4q5.error );
   t0t1.error = add_rn( t0t1.error, temp2 );

   auto r0r1 = two_sum( p6p7.sum, p8p9.sum );
   const T temp3 = add_rn( p6p7.error, p8p9.error );
   r0r1.error = add_rn( r0r1.error, temp3 );

   auto q3q4 = two_sum( t0t1.sum, r0r1.sum );
   const T temp4 = add_rn( t0t1.error, r0r1.error );
   q3q4.error = add_rn( q3q4.error, temp4 );
   auto t0t1_ = two_sum( q3q4.sum, s1t0.sum );
   t0t1_.error = add_rn( t0t1_.error, q3q4.error );

   const T mt = mul_rn( A[ 1 ], b[ 3 ] );
   t0t1_.error = add_rn( t0t1_.error, mt );
   const T mt2 = mul_rn( A[ 2 ], b[ 2 ] );
   t0t1_.error = add_rn( t0t1_.error, mt2 );
   const T mt3 = mul_rn( A[ 3 ], b[ 1 ] );
   t0t1_.error = add_rn( t0t1_.error, mt3 );

   t0t1_.error = add_rn( t0t1_.error, p6q6.error );
   t0t1_.error = add_rn( t0t1_.error, p7q7.error );
   t0t1_.error = add_rn( t0t1_.error, p8q8.error );
   t0t1_.error = add_rn( t0t1_.error, p9q9.error );
   t0t1_.error = add_rn( t0t1_.error, s2 );

   auto ren = renorm( p0q0.sum, p1p2q0.first, s0t0.sum, t0t1_.sum, t0t1_.error );

   return { ren.first, ren.second, ren.third, ren.fourth };
}

template< typename T, typename U, std::enable_if_t< std::is_arithmetic_v< U >, int > >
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
constexpr Quad< T >&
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
template< typename T, typename U, std::enable_if_t< std::is_arithmetic_v< U >, int > >
__cuda_callable__
constexpr Quad< T >
operator/( const Quad< T >& A, const U& b )
{
   if constexpr( std::is_same_v< U, double > && std::is_same_v< T, float > ) {
      return A / Quad< T >( b );
   }
  /* else if constexpr( std::is_same_v< U, T > ) {
      const double b_ = static_cast< double >( b );

      const T q0 = div_rn( A[ 0 ], b_ );  // A[ 0 ] / b_; // approximate quotient

      // Compute the remainder  a - q0 *b_
      auto t0 = two_prod( q0, b_ );
      Quad< T > r = A - Double< T >( t0.sum, t0.error );

      // Compute the first correction
      const T q1 = div_rn( r[ 0 ], b_ );  // r[ 0 ] / b_;
      t0 = two_prod( q1, b_ );
      r -= Double< T >( t0.sum, t0.error );

      // Second correction to the quotient.
      const T q2 = div_rn( r[ 0 ], b_ );  // r[ 0 ] / b_;
      t0 = two_prod( q2, b_ );
      r -= Double< T >( t0.sum, t0.error );

      // Final correction to the quotient.
      const T q3 = div_rn( r[ 0 ], b_ );  // r[ 0 ] / b_;

      auto ren = renorm( q0, q1, q2, q3 );
      return { ren.first, ren.second, ren.third, ren.fourth };
   }*/
   else if constexpr( std::is_same_v< U, double > && std::is_same_v< T, double > ) {
      const T q0 = div_rn( A[ 0 ], b );  //  A[ 0 ] / b;

      auto t0 = two_prod( q0, b );
      Quad< T > r = A - Double< T >( t0.sum, t0.error );

      const T q1 = div_rn( r[ 0 ], b );  // r[ 0 ] / b;
      t0 = two_prod( q1, b );
      r -= Double< T >( t0.sum, t0.error );

      const T q2 = div_rn( r[ 0 ], b );  // r[ 0 ] / b;
      t0 = two_prod( q2, b );
      r -= Double< T >( t0.sum, t0.error );

      const T q3 = div_rn( r[ 0 ], b );  // r[ 0 ] / b;

      auto ren = renorm( q0, q1, q2, q3 );
      return { ren.first, ren.second, ren.third, ren.fourth };
   }
   else if constexpr( std::is_same_v< U, float > && std::is_same_v< T, float > ) {  //TODO: WTF WHY THIS DOES NOT WORK??
      return A / Quad< T >( b );
   }
   else {
     const T b_ = static_cast< T >( b );

      const T q0 = div_rn( A[ 0 ], b_ );  // A[ 0 ] / b_; // approximate quotient

      // Compute the remainder  a - q0 *b_
      auto t0 = two_prod( q0, b_ );
      Quad< T > r = A - Double< T >( t0.sum, t0.error );

      // Compute the first correction
      const T q1 = div_rn( r[ 0 ], b_ );  // r[ 0 ] / b_;
      t0 = two_prod( q1, b_ );
      r -= Double< T >( t0.sum, t0.error );

      // Second correction to the quotient.
      const T q2 = div_rn( r[ 0 ], b_ );  // r[ 0 ] / b_;
      t0 = two_prod( q2, b_ );
      r -= Double< T >( t0.sum, t0.error );

      // Final correction to the quotient.
      const T q3 = div_rn( r[ 0 ], b_ );  // r[ 0 ] / b_;

      auto ren = renorm( q0, q1, q2, q3 );
      return { ren.first, ren.second, ren.third, ren.fourth };
   }
}

template< typename T >
__cuda_callable__
constexpr Quad< T >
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
constexpr Quad< T >
Quad< T >::ieee_div_D( const Quad< T >& A, const Double< T >& B_ )
{
   Quad< T > B( B_ );
   const T q0 = div_rn( A[ 0 ], B[ 0 ] );     // A[ 0 ] / B[ 0 ];
   Quad< T > r = ieee_add( A, -( B * q0 ) );  //

   const T q1 = div_rn( r[ 0 ], B[ 0 ] );  //r[ 0 ] / B[ 0 ];
   r = ieee_add( r, -( B * q1 ) );         // -= ( B * q1 );

   const T q2 = div_rn( r[ 0 ], B[ 0 ] );  // r[ 0 ] / B[ 0 ];
   r = ieee_add( r, -( B * q2 ) );         //-= ( B * q2 );

   const T q3 = div_rn( r[ 0 ], B[ 0 ] );  // r[ 0 ] / B[ 0 ];

   r = ieee_add( r, -( B * q3 ) );         //-= ( B * q3 );
   const T q4 = div_rn( r[ 0 ], B[ 0 ] );  // r[ 0 ] / B[ 0 ];

   auto ren = renorm( q0, q1, q2, q3, q4 );

   return { ren.first, ren.second, ren.third, ren.fourth };
}

template< typename T >
__cuda_callable__
constexpr Quad< T >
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
constexpr Quad< T >
Quad< T >::ieee_div( const Quad< T >& A, const Quad< T >& B )
{
   const T q0 = div_rn( A[ 0 ], B[ 0 ] );  // A[ 0 ] / B[ 0 ];
   Quad< T > r = A - ( B * q0 );           //

   const T q1 = div_rn( r[ 0 ], B[ 0 ] );  //r[ 0 ] / B[ 0 ];
   r -= ( B * q1 );                        // -= ( B * q1 );

   const T q2 = div_rn( r[ 0 ], B[ 0 ] );  // r[ 0 ] / B[ 0 ];
   r -= ( B * q2 );                        //-= ( B * q2 );

   const T q3 = div_rn( r[ 0 ], B[ 0 ] );  // r[ 0 ] / B[ 0 ];
   r -= ( B * q3 );                        //-= ( B * q3 );

   const T q4 = div_rn( r[ 0 ], B[ 0 ] );  // r[ 0 ] / B[ 0 ];

   auto ren = renorm( q0, q1, q2, q3, q4 );

   return { ren.first, ren.second, ren.third, ren.fourth };
}

template< typename T, typename U, std::enable_if_t< std::is_arithmetic_v< U >, int > >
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
#ifdef ARITHMETICS_SLOOPY_DIV
   return Quad< T >::sloppy_div( A, B );
#else
   return Quad< T >::ieee_div_D( A, B );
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
#ifdef ARITHMETICS_SLOOPY_DIV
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

#define SELF_ASSIGN_OP_Q_F_Q_D( OP_NAME, OP )                        \
   template< typename T >                                            \
   template< typename U >                                            \
   __cuda_callable__                                                 \
   constexpr Quad< T >& Quad< T >::OP_NAME( const Quad< U >& other ) \
   {                                                                 \
      Quad< T > typedOther = other;                                  \
      *this OP typedOther;                                           \
      return *this;                                                  \
   }

// Use the macro to define operators
SELF_ASSIGN_OP_Q_F_Q_D( operator+=, += )
SELF_ASSIGN_OP_Q_F_Q_D( operator-=, -= )
SELF_ASSIGN_OP_Q_F_Q_D( operator*=, *= )
SELF_ASSIGN_OP_Q_F_Q_D( operator/=, /= )

#undef SELF_ASSIGN_OP_D_F_D_D

//------------CHECK_FUNCTIONS-------------

template< typename T >
__cuda_callable__
constexpr bool
Quad< T >::is_zero() const
{
   return this->data[ 0 ] == 0.0f;
}

template< typename T >
__cuda_callable__
constexpr bool
Quad< T >::is_one() const
{
   return this->data[ 0 ] == 1.0 && this->data[ 1 ] == 0.0 && this->data[ 2 ] == 0.0 && this->data[ 3 ] == 0.0;
}

template< typename T >
__cuda_callable__
constexpr bool
Quad< T >::is_positive() const
{
   return this->data[ 0 ] > 0;
}

template< typename T >
__cuda_callable__
constexpr bool
Quad< T >::is_negative() const
{
   return this->data[ 0 ] < 0;
}

template< typename T >
__cuda_callable__
constexpr bool
Quad< T >::is_inf() const
{
   return std::isinf( this->data[ 0 ] ) || std::isinf( this->data[ 1 ] ) || std::isinf( this->data[ 2 ] )
       || std::isinf( this->data[ 3 ] );
}

template< typename T >
__cuda_callable__
constexpr bool
Quad< T >::is_nan() const
{
   return std::isnan( this->data[ 0 ] ) || std::isnan( this->data[ 1 ] ) || std::isnan( this->data[ 2 ] )
       || std::isnan( this->data[ 3 ] );
}

//-----------------EQUALITY-----------------
template< typename T, typename U, std::enable_if_t< std::is_arithmetic_v< U >, int > >
__cuda_callable__
constexpr bool
operator==( const Quad< T >& A, const U& b )
{
   if constexpr( std::is_same_v< T, float > && std::is_same_v< U, double > ) {
      Quad< T > B( b );
      return A == B;
   }
   else {
      return A[ 0 ] == b && A[ 1 ] == 0 && A[ 2 ] == 0 && A[ 3 ] == 0;
   }
}

template< typename T, typename U, std::enable_if_t< std::is_arithmetic_v< U >, int > >
__cuda_callable__
constexpr bool
operator==( const U& a, const Quad< T >& B )
{
   return B == a;
}

template< typename T >
__cuda_callable__
constexpr bool
operator==( const Quad< T >& A, const Double< T >& B )
{
   return A[ 0 ] == B[ 0 ] && A[ 1 ] == B[ 1 ] && A[ 2 ] == 0 && A[ 3 ] == 0;
}

template< typename T >
__cuda_callable__
constexpr bool
operator==( const Double< T >& A, const Quad< T >& B )
{
   return B == A;
}

template< typename T >
__cuda_callable__
constexpr bool
operator==( const Quad< T >& A, const Quad< T >& B )
{
   return A[ 0 ] == B[ 0 ] && A[ 1 ] == B[ 1 ] && A[ 2 ] == B[ 2 ] && A[ 3 ] == B[ 3 ];
}

//-----------------NOT EQUAL-----------------
template< typename T, typename U, std::enable_if_t< std::is_arithmetic_v< U >, int > >
__cuda_callable__
constexpr bool
operator!=( const Quad< T >& A, const U& b )
{
   return ! ( A == b );
}

template< typename T >
__cuda_callable__
constexpr bool
operator!=( const Quad< T >& A, const Double< T >& B )
{
   return ! ( A == B );
}

template< typename T >
__cuda_callable__
constexpr bool
operator!=( const Quad< T >& A, const Quad< T >& B )
{
   return ! ( A == B );
}

// Symmetric operators for when Quad is the second operand
template< typename T, typename U, std::enable_if_t< std::is_arithmetic_v< U >, int > >
__cuda_callable__
constexpr bool
operator!=( const U& a, const Quad< T >& B )
{
   return ! ( a == B );
}

template< typename T >
__cuda_callable__
constexpr bool
operator!=( const Double< T >& A, const Quad< T >& B )
{
   return ! ( A == B );
}

//-----------------LESS THAN-----------------
template< typename T, typename U, std::enable_if_t< std::is_arithmetic_v< U >, int > >
__cuda_callable__
constexpr bool
operator<( const Quad< T >& A, const U& b )
{
   if constexpr( std::is_same_v< T, float > && std::is_same_v< U, double > ) {
      Quad< T > B( b );
      return A < B;
   }
   else {
      return A[ 0 ] < b || ( A[ 0 ] == b && A[ 1 ] < 0.0 );
   }
}

template< typename T, typename U, std::enable_if_t< std::is_arithmetic_v< U >, int > >
__cuda_callable__
constexpr bool
operator<( const U& a, const Quad< T >& B )
{
   return ! ( B <= a );
}

template< typename T >
__cuda_callable__
constexpr bool
operator<( const Quad< T >& A, const Double< T >& B )
{
   return A[ 0 ] < B[ 0 ] || ( A[ 0 ] == B[ 0 ] && ( A[ 1 ] < B[ 1 ] || ( A[ 1 ] == B[ 1 ] && A[ 2 ] < 0.0 ) ) );
}

template< typename T >
__cuda_callable__
constexpr bool
operator<( const Double< T >& A, const Quad< T >& B )
{
   return ! ( B <= A );
}

template< typename T >
__cuda_callable__
constexpr bool
operator<( const Quad< T >& A, const Quad< T >& B )
{
   return A[ 0 ] < B[ 0 ]
       || ( A[ 0 ] == B[ 0 ]
            && ( A[ 1 ] < B[ 1 ] || ( A[ 1 ] == B[ 1 ] && ( A[ 2 ] < B[ 2 ] || ( A[ 2 ] == B[ 2 ] && A[ 3 ] < B[ 3 ] ) ) ) ) );
}

//-----------------LESS THAN OR EQUAL-----------------
template< typename T, typename U, std::enable_if_t< std::is_arithmetic_v< U >, int > >
__cuda_callable__
constexpr bool
operator<=( const Quad< T >& A, const U& b )
{
   if constexpr( std::is_same_v< T, float > && std::is_same_v< U, double > ) {
      Quad< T > B( b );
      return A <= B;
   }
   else {
      return A[ 0 ] < b || ( A[ 0 ] == b && A[ 1 ] <= 0.0 );
   }
}

template< typename T, typename U, std::enable_if_t< std::is_arithmetic_v< U >, int > >
__cuda_callable__
constexpr bool
operator<=( const U& a, const Quad< T >& B )
{
   return B >= a;
}

template< typename T >
__cuda_callable__
constexpr bool
operator<=( const Quad< T >& A, const Double< T >& B )
{
   return A[ 0 ] < B[ 0 ] || ( A[ 0 ] == B[ 0 ] && ( A[ 1 ] < B[ 1 ] || ( A[ 1 ] == B[ 1 ] && A[ 2 ] <= 0.0 ) ) );
}

template< typename T >
__cuda_callable__
constexpr bool
operator<=( const Double< T >& A, const Quad< T >& B )
{
   return B >= A;
}

template< typename T >
__cuda_callable__
constexpr bool
operator<=( const Quad< T >& A, const Quad< T >& B )
{
   return A[ 0 ] < B[ 0 ]
       || ( A[ 0 ] == B[ 0 ]
            && ( A[ 1 ] < B[ 1 ] || ( A[ 1 ] == B[ 1 ] && ( A[ 2 ] < B[ 2 ] || ( A[ 2 ] == B[ 2 ] && A[ 3 ] <= B[ 3 ] ) ) ) ) );
}
//-----------------GREATER THAN---------------
// Quad > U (arithmetic)
template< typename T, typename U, std::enable_if_t< std::is_arithmetic_v< U >, int > >
__cuda_callable__
constexpr bool
operator>( const Quad< T >& A, const U& b )
{
   return b < A;
}

// U > Quad
template< typename T, typename U, std::enable_if_t< std::is_arithmetic_v< U >, int > >
__cuda_callable__
constexpr bool
operator>( const U& a, const Quad< T >& B )
{
   return B < a;
}

// Quad > Double
template< typename T >
__cuda_callable__
constexpr bool
operator>( const Quad< T >& A, const Double< T >& B )
{
   return B < A;
}

// Double > Quad
template< typename T >
__cuda_callable__
constexpr bool
operator>( const Double< T >& A, const Quad< T >& B )
{
   return B < A;
}

// Quad > Quad
template< typename T >
__cuda_callable__
constexpr bool
operator>( const Quad< T >& A, const Quad< T >& B )
{
   return B < A;
}
//-----------------GREATER THAN OR EQUAL-----------------
template< typename T, typename U, std::enable_if_t< std::is_arithmetic_v< U >, int > >
__cuda_callable__
constexpr bool
operator>=( const Quad< T >& A, const U& b )
{
   if constexpr( std::is_same_v< T, float > && std::is_same_v< U, double > ) {
      Quad< T > B( b );
      return A >= B;
   }
   else {
      return A[ 0 ] > b || ( A[ 0 ] == b && A[ 1 ] >= 0.0 );
   }
}

template< typename T, typename U, std::enable_if_t< std::is_arithmetic_v< U >, int > >
__cuda_callable__
constexpr bool
operator>=( const U& a, const Quad< T >& B )
{
   return B <= a;
}

template< typename T >
__cuda_callable__
constexpr bool
operator>=( const Quad< T >& A, const Double< T >& B )
{
   return A[ 0 ] > B[ 0 ] || ( A[ 0 ] == B[ 0 ] && ( A[ 1 ] > B[ 1 ] || ( A[ 1 ] == B[ 1 ] && A[ 2 ] >= 0.0 ) ) );
}

template< typename T >
__cuda_callable__
constexpr bool
operator>=( const Double< T >& A, const Quad< T >& B )
{
   return B <= A;
}

template< typename T >
__cuda_callable__
constexpr bool
operator>=( const Quad< T >& A, const Quad< T >& B )
{
   return A[ 0 ] > B[ 0 ]
       || ( A[ 0 ] == B[ 0 ]
            && ( A[ 1 ] > B[ 1 ] || ( A[ 1 ] == B[ 1 ] && ( A[ 2 ] > B[ 2 ] || ( A[ 2 ] == B[ 2 ] && A[ 3 ] >= B[ 3 ] ) ) ) ) );
}

// Min/Max functions
template< typename T >
__cuda_callable__
constexpr Quad< T >
min( const Quad< T >& a, const Quad< T >& b )
{
   return ( a < b ) ? a : b;
}

template< typename T >
__cuda_callable__
constexpr Quad< T >
max( const Quad< T >& a, const Quad< T >& b )
{
   return ( a < b ) ? b : a;
}

template< typename T >
__cuda_callable__
constexpr Quad< T >
min( const Quad< T >& a, const Double< T >& b )
{
   if( a < b )
      return a;
   else
      return Quad( b );
}

template< typename T >
__cuda_callable__
constexpr Quad< T >
min( const Double< T >& a, const Quad< T >& b )
{
   if( a < b )
      return Quad( a );
   else
      return b;
}

template< typename T >
__cuda_callable__
constexpr Quad< T >
max( const Quad< T >& a, const Double< T >& b )
{
   if( a > b )
      return a;
   else
      return Quad( b );
}

template< typename T >
__cuda_callable__
constexpr Quad< T >
max( const Double< T >& a, const Quad< T >& b )
{
   if( a > b )
      return Quad( a );
   else
      return b;
}

template< typename T, typename U, std::enable_if_t< std::is_arithmetic_v< U >, int > >
__cuda_callable__
constexpr Quad< T >
min( const Quad< T >& a, const U& b )
{
   if( a < b )
      return a;
   else
      return b;
}

template< typename T, typename U, std::enable_if_t< std::is_arithmetic_v< U >, int > >
__cuda_callable__
constexpr Quad< T >
max( const Quad< T >& a, const U& b )
{
   if( a < b )
      return b;
   else
      return a;
}

template< typename T, typename U, std::enable_if_t< std::is_arithmetic_v< U >, int > >
__cuda_callable__
constexpr Quad< T >
min( const U& a, const Quad< T >& b )
{
   if( a < b )
      return a;
   else
      return b;
}

template< typename T, typename U, std::enable_if_t< std::is_arithmetic_v< U >, int > >
__cuda_callable__
constexpr Quad< T >
max( const U& a, const Quad< T >& b )
{
   if( a < b )
      return b;
   else
      return a;
}

// Three-way Quad min/max
template< typename T >
__cuda_callable__
constexpr Quad< T >
min( const Quad< T >& a, const Quad< T >& b, const Quad< T >& c )
{
   return ( a < b ) ? ( ( a < c ) ? a : c ) : ( ( b < c ) ? b : c );
}

template< typename T >
__cuda_callable__
constexpr Quad< T >
max( const Quad< T >& a, const Quad< T >& b, const Quad< T >& c )
{
   return ( a > b ) ? ( ( a > c ) ? a : c ) : ( ( b > c ) ? b : c );
}
template< typename T, typename U >
__cuda_callable__
constexpr Quad< std::common_type_t< T, U > >
min( const Quad< T >& a, const Quad< U >& b )
{
   if( a < b )
      return a;
   else
      return b;
}

template< typename T, typename U >
__cuda_callable__
constexpr Quad< std::common_type_t< T, U > >
max( const Quad< T >& a, const Quad< U >& b )
{
   if( a < b )
      return b;
   else
      return a;
}
// ----------------- SQR POW NPWR------------

template< typename T >
__cuda_callable__
constexpr Quad< T >
sqr( const Quad< T >& A )
{
   auto p0q0 = two_sqr( A[ 0 ] );
   auto p1q1 = two_prod( mul_rn( static_cast< T >( 2.0 ), A[ 0 ] ), A[ 1 ] );
   auto p2q2 = two_prod( mul_rn( static_cast< T >( 2.0 ), A[ 0 ] ), A[ 2 ] );
   auto p3q3 = two_sqr( A[ 1 ] );

   auto p1q0 = two_sum( p0q0.error, p1q1.sum );

   auto q0q1 = two_sum( p1q0.error, p1q1.error );
   auto p2p3 = two_sum( p2q2.sum, p3q3.sum );

   auto s0t0 = two_sum( q0q1.sum, p2p3.sum );
   auto s1t1 = two_sum( q0q1.error, p2p3.error );

   auto s1t0 = two_sum( s1t1.sum, s0t0.error );

   auto s1t0_ = quick_two_sum( s1t0.sum, add_rn( s1t0.error, s1t1.error ) );
   auto p2t1 = quick_two_sum( s0t0.sum, s1t0_.sum );
   auto p3q0 = quick_two_sum( p2t1.error, s1t0_.error );

   auto p4p5 = two_sum( mul_rn( mul_rn( static_cast< T >( 2.0 ), A[ 0 ] ), A[ 3 ] ),
                        mul_rn( mul_rn( static_cast< T >( 2.0 ), A[ 1 ] ), A[ 2 ] ) );
   auto q2q3 = two_sum( p2q2.error, p3q3.error );

   auto t0t1 = two_sum( p4p5.sum, q2q3.sum );

   auto p3p4 = two_sum( p3q0.sum, t0t1.sum );

   auto ren = renorm( p0q0.sum,
                      p1q0.sum,
                      p2t1.sum,
                      p3p4.sum,
                      add_rn( add_rn( add_rn( add_rn( p3p4.error, p3q0.error ), t0t1.error ), p4p5.error ), q2q3.error ) );
   return { ren.first, ren.second, ren.third, ren.fourth };
}

template< typename T >
__cuda_callable__
constexpr Quad< T >
pow( const Quad< T >& A, int n )
{
   if( n == 0 )
      return 1.0;

   Quad< T > r = A;     // odd-case multiplier
   Quad< T > s = 1.0f;  // current answer
   int N = std::abs( n );

   if( N > 1 ) {
      // Use binary exponentiation.
      while( N > 0 ) {
         if( N % 2 == 1 ) {
            // If odd, multiply by r. Note eventually N = 1, so this
            // eventually executes.
            s *= r;
         }
         N /= 2;
         if( N > 0 )
            r = sqr( r );
      }
   }
   else {
      s = r;
   }

   if( n < 0 )
      return 1.0f / s;

   return s;
}

template< typename T >
__cuda_callable__
constexpr Quad< T >
pow( const Quad< T >& A, const Quad< T >& B )
{
   return exp( B * log( A ) );
}

template< typename T >
__cuda_callable__
constexpr Quad< T >
npwr( const Quad< T >& A, int n )
{
   return pow( A, n );
}

// ------------ EXP & LOG ---------

template< typename T >
__cuda_callable__
constexpr Quad< T >
ldexp( const Quad< T >& A, int n )
{
   return { std::ldexp( A[ 0 ], n ), std::ldexp( A[ 1 ], n ), std::ldexp( A[ 2 ], n ), std::ldexp( A[ 3 ], n ) };
}

template< typename T >
__cuda_callable__
constexpr Quad< T >
exp( const Quad< T >& A )
{
   /* Strategy:  We first reduce the size of x by noting that

           exp(kr + m * log(2)) = 2^m * exp(r)^k

      where m and k are integers.  By choosing m appropriately
      we can make |kr| <= log(2) / 2 = 0.347.  Then exp(r) is
      evaluated using the familiar Taylor series.  Reducing the
      argument substantially speeds up the convergence.       */

   const T k = std::ldexp( static_cast< T >( 1.0 ), 16 );
   const T inv_k = static_cast< T >( 1.0 ) / k;

   if constexpr( std::is_same_v< T, double > ) {
      if( A[ 0 ] <= -709.0 )
         return 0.0;

      if( A[ 0 ] >= 709.0 )
         return Quad< T >::_inf();
   }

   else if constexpr( std::is_same_v< T, float > ) {
      if( A[ 0 ] <= -88.0f )
         return 0.0f;

      if( A[ 0 ] >= 88.0f )
         return Quad< T >::_inf();
   }

   if( A.is_zero() )
      return static_cast< T >( 1.0 );

   if( A.is_one() )
      return Quad< T >::_e();

   T m = std::floor( A[ 0 ] / Quad< T >::_log2()[ 0 ] + static_cast< T >( 0.5 ) );
   Quad< T > R = mul_pwr2( A - Quad< T >::_log2() * m, inv_k );
   Quad< T > S;
   Quad< T > P;
   Quad< T > TT;
   T thresh = inv_k * Quad< T >::_eps();

   P = sqr( R );
   S = R + mul_pwr2( P, static_cast< T >( 0.5 ) );
   int i = 0;
   do {
      P *= R;
      TT = P * Quad< T >::_inv_factor( i++ );
      S += TT;
   } while( std::abs( to_T( TT ) ) > thresh && i < 9 );

   S = mul_pwr2( S, static_cast< T >( 2.0 ) ) + sqr( S );
   S = mul_pwr2( S, static_cast< T >( 2.0 ) ) + sqr( S );
   S = mul_pwr2( S, static_cast< T >( 2.0 ) ) + sqr( S );
   S = mul_pwr2( S, static_cast< T >( 2.0 ) ) + sqr( S );
   S = mul_pwr2( S, static_cast< T >( 2.0 ) ) + sqr( S );
   S = mul_pwr2( S, static_cast< T >( 2.0 ) ) + sqr( S );
   S = mul_pwr2( S, static_cast< T >( 2.0 ) ) + sqr( S );
   S = mul_pwr2( S, static_cast< T >( 2.0 ) ) + sqr( S );
   S = mul_pwr2( S, static_cast< T >( 2.0 ) ) + sqr( S );
   S = mul_pwr2( S, static_cast< T >( 2.0 ) ) + sqr( S );
   S = mul_pwr2( S, static_cast< T >( 2.0 ) ) + sqr( S );
   S = mul_pwr2( S, static_cast< T >( 2.0 ) ) + sqr( S );
   S = mul_pwr2( S, static_cast< T >( 2.0 ) ) + sqr( S );
   S = mul_pwr2( S, static_cast< T >( 2.0 ) ) + sqr( S );
   S = mul_pwr2( S, static_cast< T >( 2.0 ) ) + sqr( S );
   S = mul_pwr2( S, static_cast< T >( 2.0 ) ) + sqr( S );
   S += static_cast< T >( 1.0 );
   return ldexp( S, static_cast< int >( m ) );
}

/* Logarithm.  Computes log(x) in quad-T precision.
   This is a natural logarithm (i.e., base e).            */

template< typename T >
__cuda_callable__
constexpr Quad< T >
log( const Quad< T >& A )
{
   /* Strategy.  The Taylor series for log converges much more
      slowly than that of exp, due to the lack of the factorial
      term in the denominator.  Hence this routine instead tries
      to determine the root of the function

          f(x) = exp(x) - a

      using Newton iteration.  The iteration is given by

          x' = x - f(x)/f'(x)
             = x - (1 - a * exp(-x))
             = x + a * exp(-x) - 1.

      Two iteration is needed, since Newton's iteration
      approximately Ts the number of digits per iteration. */

   if( A.is_one() ) {
      return static_cast< T >( 0.0 );
   }

   if( A[ 0 ] <= 0.0 ) {
      Quad< T >::error( "(Quad<T>::log): Non-positive argument." );
      return Quad< T >::_nan();
   }

   if( A[ 0 ] == 0.0 ) {
      return -Quad< T >::_inf();
   }

   Quad< T > x = std::log( A[ 0 ] ); /* Initial approximation */

   x = x + A * exp( -x ) - static_cast< T >( 1.0 );
   x = x + A * exp( -x ) - static_cast< T >( 1.0 );
   x = x + A * exp( -x ) - static_cast< T >( 1.0 );

   return x;
}

template< typename T >
__cuda_callable__
constexpr Quad< T >
log10( const Quad< T >& A )
{
   return log( A ) / Quad< T >::_log10();
}

template< typename T >
__cuda_callable__
constexpr Quad< T >
log2( const Quad< T >& A )
{
   return log( A ) / Quad< T >::_log2();
}
//---------------- SQRT N NROOT ------------------

template< typename T >
__cuda_callable__
constexpr Quad< T >
sqrt( const Quad< T >& A )
{
   /* Strategy:

    Perform the following Newton iteration:
      x = 1/ sqrt(A);
      f(x) = 1 / sqr(x) - A;
      x' = x - f(x)/f'(x)
      x' = x + (1 - A * x^2) * x / 2;

    which converges to 1/sqrt(A), starting with the
    double precision approximation to 1/sqrt(A).
    Since Newton's iteration more or less doubles the
    number of correct digits, we only need to perform it
    twice.
 */
   if( A.is_zero() )
      return 0.0;

   if( A.is_negative() ) {
      Quad< T >::error( "(Quad<T>::sqrt): Negative argument." );
      return Quad< T >::_nan();
   }

   Quad< T > R = ( static_cast< T >( 1.0 ) / std::sqrt( A[ 0 ] ) );
   Quad< T > H = mul_pwr2( A, static_cast< T >( 0.5 ) );

   R += ( ( static_cast< T >( 0.5 ) - H * sqr( R ) ) * R );
   R += ( ( static_cast< T >( 0.5 ) - H * sqr( R ) ) * R );
   R += ( ( static_cast< T >( 0.5 ) - H * sqr( R ) ) * R );

   R *= A;  // A^(-1/2) * A
   return R;
}

template< typename T >
__cuda_callable__
constexpr Quad< T >
nroot( const Quad< T >& A, int n )
{
   /* Strategy:  Use Newton's iteration to solve

         1/(x^n) - A = 0

      Newton iteration becomes

         x' = x + x * (1 - A * x^n) / n

      Since Newton's iteration converges quadratically,
      we only need to perform it twice.

    */
   if( n <= 0 ) {
      Quad< T >::error( "(Quad<T>::nroot): N must be positive." );
      return Quad< T >::_nan();
   }

   if( n % 2 == 0 && A.is_negative() ) {
      Quad< T >::error( "(Quad<T>::nroot): Negative argument for even n." );
      return Quad< T >::_nan();
   }

   if( n == 1 ) {
      return A;
   }
   if( n == 2 ) {
      return sqrt( A );
   }
   if( A.is_zero() ) {
      return Quad< T >( static_cast< T >( 0.0 ) );
   }

   T T_n = static_cast< T >( n );

   /* Note  a^{-1/n} = exp(-log(a)/n) */
   Quad< T > R = abs( A );
   Quad< T > X = std::exp( -std::log( R[ 0 ] ) / T_n );  //first guess

   /* Perform Newton's iteration. */

   X += X * ( static_cast< T >( 1.0 ) - R * npwr( X, n ) ) / T_n;
   X += X * ( static_cast< T >( 1.0 ) - R * npwr( X, n ) ) / T_n;
   X += X * ( static_cast< T >( 1.0 ) - R * npwr( X, n ) ) / T_n;

   if( A[ 0 ] < static_cast< T >( 0.0 ) ) {
      X = -X;
   }
   return static_cast< T >( 1.0 ) / X;
}

template< typename T >
__cuda_callable__
constexpr Quad< T >
cbrt( const Quad< T >& A )
{
   return nroot( A, 3 );
}
//----------------HELP FUNCTIONS------------------
template< typename T >
__cuda_callable__
void
Quad< T >::error( const char* msg )
{
   if( msg == nullptr )
      msg = "";

#ifdef __CUDA_ARCH__
   printf( "ERROR: %s\n", msg );
   assert( false );
#else
   throw std::runtime_error( std::string( "ERROR: " ) + msg );
#endif
}

template< typename T >
__cuda_callable__
constexpr T
to_T( const Quad< T >& A )
{
   return A[ 0 ];
}

template< typename T >
__cuda_callable__
constexpr int
to_int( const Quad< T >& A )
{
   if constexpr( std::is_same_v< T, double > ) {
      return static_cast< int >( A[ 0 ] );
   }
   else if constexpr( std::is_same_v< T, float > ) {
      return static_cast< int >( A[ 0 ] ) + static_cast< int >( A[ 1 ] );
   }
}

template< typename T >
__cuda_callable__
constexpr Quad< T >
floorQ( const Quad< T >& A )
{
   T x1 = std::floor( A[ 0 ] );

   if( x1 != A[ 0 ] ) {
      return Quad< T >( x1, static_cast< T >( 0.0 ), static_cast< T >( 0.0 ), static_cast< T >( 0.0 ) );
   }
   T x2 = std::floor( A[ 1 ] );
   if( x2 != A[ 1 ] ) {
      auto ren = renorm( x1, x2, static_cast< T >( 0.0 ), static_cast< T >( 0.0 ) );
      return { ren.first, ren.second, ren.third, ren.fourth };
   }
   T x3 = std::floor( A[ 2 ] );
   if( x3 != A[ 2 ] ) {
      auto ren = renorm( x1, x2, x3, static_cast< T >( 0.0 ) );
      return { ren.first, ren.second, ren.third, ren.fourth };
   }
   T x4 = std::floor( A[ 3 ] );
   auto ren = renorm( x1, x2, x3, x4 );
   return { ren.first, ren.second, ren.third, ren.fourth };
}

template< typename T >
__cuda_callable__
constexpr Quad< T >
ceilQ( const Quad< T >& A )
{
   T x1 = std::ceil( A[ 0 ] );

   if( x1 != A[ 0 ] ) {
      return Quad< T >( x1, static_cast< T >( 0.0 ), static_cast< T >( 0.0 ), static_cast< T >( 0.0 ) );
   }
   T x2 = std::ceil( A[ 1 ] );
   if( x2 != A[ 1 ] ) {
      auto ren = renorm( x1, x2, static_cast< T >( 0.0 ), static_cast< T >( 0.0 ) );
      return { ren.first, ren.second, ren.third, ren.fourth };
   }
   T x3 = std::ceil( A[ 2 ] );
   if( x3 != A[ 2 ] ) {
      auto ren = renorm( x1, x2, x3, static_cast< T >( 0.0 ) );
      return { ren.first, ren.second, ren.third, ren.fourth };
   }
   T x4 = std::ceil( A[ 3 ] );
   auto ren = renorm( x1, x2, x3, x4 );
   return { ren.first, ren.second, ren.third, ren.fourth };
}

template< typename T >
__cuda_callable__
constexpr int
floor( const Quad< T >& A )
{
   return to_int( floorQ( A ) );
}

template< typename T >
__cuda_callable__
constexpr int
ceil( const Quad< T >& A )
{
   return to_int( ceilQ( A ) );
}

template< typename T >
__cuda_callable__
constexpr Quad< T >
abs( const Quad< T >& A )
{
   return ( A[ 0 ] < 0.0 ) ? -A : A;
}

template< typename T >
__cuda_callable__
constexpr Quad< T >
inv( const Quad< T >& A )
{
   return static_cast< T >( 1.0 ) / A;
}

template< typename T >
__cuda_callable__
constexpr Quad< T >
nint( const Quad< T >& A )
{
   T x0, x1, x2, x3;

   x0 = nint( A[ 0 ] );
   x1 = x2 = x3 = static_cast< T >( 0.0 );

   if( x0 == A[ 0 ] ) {
      /* First double is already an integer. */
      x1 = nint( A[ 1 ] );

      if( x1 == A[ 1 ] ) {
         /* Second double is already an integer. */
         x2 = nint( A[ 2 ] );

         if( x2 == A[ 2 ] ) {
            /* Third double is already an integer. */
            x3 = nint( A[ 3 ] );
         }
         else {
            if( std::abs( x2 - A[ 2 ] ) == 0.5f && A[ 3 ] < 0.0f ) {
               x2 -= static_cast< T >( 1.0 );
            }
         }
      }
      else {
         if( std::abs( x1 - A[ 1 ] ) == 0.5f && A[ 2 ] < 0.0f ) {
            x1 -= static_cast< T >( 1.0 );
         }
      }
   }
   else {
      /* First double is not an integer. */
      if( std::abs( x0 - A[ 0 ] ) == 0.5f && A[ 1 ] < 0.0f ) {
         x0 -= static_cast< T >( 1.0 );
      }
   }

   renorm( x0, x1, x2, x3 );
   return { x0, x1, x2, x3 };
}
}  //namespace TNL::Arithmetics
#endif
