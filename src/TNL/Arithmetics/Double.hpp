// SPDX-FileComment: This file is part of TNL - Template Numerical Library (https://tnl-project.org/)
// SPDX-License-Identifier: MIT

/***
 * Authors:
 * Oberhuber Tomas, tomas.oberhuber@fjfi.cvut.cz
 * Stloukal Frantisek, fstlouka@cern.ch
 */
#ifndef TNL_Arithmetics_DOUBLE_HPP
#define TNL_Arithmetics_DOUBLE_HPP

#include <sys/types.h>
#include <type_traits>
#pragma once

#include "Double.h"

#include <TNL/Assert.h>

namespace TNL::Arithmetics {

/*template< typename T >
__cuda_callable__
constexpr Double< T >::Double()
{
   zeroDouble( data );
}
*/

template< typename T >
__cuda_callable__
constexpr Double< T >::Double( T hi, T lo )
{
   data[ 0 ] = hi;
   data[ 1 ] = lo;
}

template< typename T >
__cuda_callable__
constexpr Double< T >::Double( int value )
{
   data[ 0 ] = static_cast< T >( value );
   data[ 1 ] = 0.0F;
}

/*template< typename T >
__cuda_callable__
Double< T >::Double( u_int32_t value )
{
   data[ 0 ] = static_cast< T >( value );
   data[ 1 ] = 0.0F;
}*/

template< typename T >
__cuda_callable__
constexpr Double< T >::Double( float rhs )
{
   if constexpr( std::is_same_v< T, float > ) {
      data[ 0 ] = rhs;
      data[ 1 ] = 0.0F;
   }
   else {
      data[ 0 ] = static_cast< T >( rhs );
      data[ 1 ] = 0.0;
   }
}

template< typename T >
__cuda_callable__
constexpr Double< T >::Double( double rhs )
{
   if constexpr( std::is_same_v< T, float > ) {
      T rhs_lo;
      T rhs_hi;
      auto sp = split<double,float>( rhs );
      rhs_hi = sp.sum;
      rhs_lo = sp.error;
      data[ 0 ] = rhs_hi;
      data[ 1 ] = rhs_lo;
   }
   else {
      data[ 0 ] = rhs;
      data[ 1 ] = 0.0;
   }
}

template< typename T >
template< typename U >
__cuda_callable__
constexpr Double< T >::Double( const Double< U >& Other )
{
   if constexpr( std::is_same_v< T, float > && std::is_same_v< U, double > ) {
      T rhs_lo;
      T rhs_hi;
      auto sp = split<double,float>( Other[ 0 ]);
      rhs_hi = sp.sum;
      rhs_lo = sp.error;
      data[ 0 ] = rhs_hi;
      data[ 1 ] = rhs_lo;
   }
   else if constexpr( std::is_same_v< U, float > && std::is_same_v< T, double > ) {
      auto tsRes = two_sum( static_cast< T >( Other[ 0 ] ), static_cast< T >( Other[ 1 ] ) );
      data[ 0 ] = tsRes.sum;
      data[ 1 ] = tsRes.error;
   }
   else {
      TNL_ASSERT_TRUE( 1, "Can't convert Double<T> from Double<U> for this specific set." );
   }
}

template< typename T >
template< typename U >
__cuda_callable__
constexpr Double< T >&
Double< T >::operator=( const Double< U >& Other )
{
   if constexpr( std::is_same_v< T, float > && std::is_same_v< U, double > ) {
      T rhs_lo;
      T rhs_hi;
      auto sp = split<double,float>( Other[ 0 ]);
      rhs_hi = sp.sum;
      rhs_lo = sp.error;
      data[ 0 ] = rhs_hi;
      data[ 1 ] = rhs_lo;
   }
   else if constexpr( std::is_same_v< U, float > && std::is_same_v< T, double > ) {
      data[ 0 ] = two_sum( static_cast< T >( Other[ 0 ] ), static_cast< T >( Other[ 1 ] ), data[ 1 ] );
   }
   else {
      TNL_ASSERT_TRUE( 1, "Can't convert Double<T> from Double<U> for this specific set." );
   }
   return *this;
}

/*template< typename T >
__cuda_callable__
constexpr Double<T>&
Double<T>::operator=( const float& other )
{
   *this = Double< T >( other );
   return *this;
}


template< typename T >
__cuda_callable__
constexpr Double<T>&
Double<T>::operator=( const double& other )
{
   *this = Double< T >( other );
   return *this;
}

template< typename T >
__cuda_callable__
constexpr Double<T>&
Double<T>::operator=( const int& other )
{
   *this = Double< T >( other );
   return *this;
}*/

template< typename T >
__cuda_callable__
constexpr T&
Double< T >::operator[]( int idx )
{
   TNL_ASSERT_GE( idx, 0, "Can't access element of TNL::Double<T> at index lower than 0." );
   TNL_ASSERT_LE( idx, 1, "Can't access element of TNL::Double<T> at index higher than 1." );
   return data[ idx ];
}

template< typename T >
__cuda_callable__
constexpr const T&
Double< T >::operator[]( int idx ) const
{
   TNL_ASSERT_GE( idx, 0, "Can't access element of TNL::Double<T> at index lower than 0." );
   TNL_ASSERT_LE( idx, 1, "Can't access element of TNL::Double<T> at index higher than 1." );
   return data[ idx ];
}

//--------------ADDS-------------

template< typename T >
template< typename U >
__cuda_callable__
constexpr
inline Double< T >&
Double< T >::operator+=( const U& a )
{
   if constexpr( std::is_same_v< T, float > && std::is_same_v< U, double > ) {
      Double< T > A( a );
      *this += A;
      return *this;
   }
   else if constexpr( ! std::is_same_v< U, T > )  //todo everywhere
   {
      T s1;
      T s2;
      T A = static_cast< T >( a );
      auto tsRes = two_sum( data[ 0 ], A );
      s1 = tsRes.sum;
      s2 = tsRes.error;
      s2 += data[ 1 ];
      auto qtsRes = quick_two_sum( s1, s2 );
      data[ 0 ] = qtsRes.sum;
      data[ 1 ] = qtsRes.error;
      return *this;
   }
   else {
      T s1;
      T s2;
      auto tsRes = two_sum( data[ 0 ], a );
      s1 = tsRes.sum;
      s2 = tsRes.error;
      s2 += data[ 1 ];
      auto qtsRes = quick_two_sum( s1, s2 );
      data[ 0 ] = qtsRes.sum;
      data[ 1 ] = qtsRes.error;
      return *this;
   }
}

template< typename T >
__cuda_callable__
constexpr
inline Double< T >&
Double< T >::operator+=( const Double< T >& A )
{
#ifndef ARITHMETICS_IEEE_ADD
   T s;
   T e;
   auto tsRes = two_sum( this->data[ 0 ], A.data[ 0 ] );
   s = tsRes.sum;
   e = tsRes.error;
   e += this->data[ 1 ];
   e += A.data[ 1 ];
   auto qtsRes = quick_two_sum( s, e );
   this->data[ 0 ] = qtsRes.sum;
   this->data[ 1 ] = qtsRes.error;
   return *this;
#else
   T s1, s2, t1, t2;
   auto tsRes = two_sum( this->data[ 0 ], a.data[ 0 ] );
   s1 = tsRes.sum;
   s2 = tsRes.error;
   auto tsRes2 = two_sum( this->data[ 1 ], a.data[ 1 ] );
   t1 = tsRes2.sum;
   t2 = tsRes2.error;
   s2 += t1;
   auto qtsRes = quick_two_sum( s1, s2 );
   s1 = qtsRes.sum;
   s2 = qtsRes.error;
   s2 += t2;
   auto qtsRes2 = quick_two_sum( s1, s2 );
   this->data[ 0 ] = qtsRes2.sum;
   this->data[ 1 ] = qtsRes2.error;
   return *this;
#endif
}

template< typename T >
__cuda_callable__
constexpr
inline Double< T >
Double< T >::add( T a, T b )
{
   T s;
   T e;
   auto tsRes = two_sum( a, b );
   s = tsRes.sum;
   e = tsRes.error;
   return Double< T >( s, e );
}

template< typename T >
__cuda_callable__
constexpr
inline Double< T >
Double< T >::ieee_add( const Double< T >& a, const Double< T >& b )
{
   T s1;
   T s2;
   T t1;
   T t2;

   auto tsRes = two_sum( a[ 0 ], b[ 0 ] );
   s1 = tsRes.sum;
   s2 = tsRes.error;
   auto tsRes2 = two_sum( a[ 1 ], b[ 1 ] );
   t1 = tsRes2.sum;
   t2 = tsRes2.error;
   s2 += t1;
   auto qtsRes = quick_two_sum( s1, s2 );
   s1 = qtsRes.sum;
   s2 = qtsRes.error;
   s2 += t2;
   auto qtsRes2 = quick_two_sum( s1, s2 );
   s1 = qtsRes2.sum;
   s2 = qtsRes2.error;
   return Double< T >( s1, s2 );
}

template< typename T >
__cuda_callable__
constexpr
inline Double< T >
Double< T >::sloppy_add( const Double< T >& a, const Double< T >& b )
{
   T s;
   T e;

   auto tsRes = two_sum( a[ 0 ], b[ 0 ] );
   s = tsRes.sum;
   e = tsRes.error;
   e += ( a[ 1 ] + b[ 1 ] );
   auto qtsRes = quick_two_sum( s, e );
   return Double< T >( qtsRes.sum, qtsRes.error );
}

// end of methods begin of functions

template< typename T, typename U, std::enable_if_t< std::is_arithmetic_v< U > || std::is_same_v< U, Double< T > >, int > >
__cuda_callable__
constexpr
inline Double< T >
operator+( const Double< T >& A, const U& b )
{
   if constexpr( std::is_same_v< T, float > && std::is_same_v< U, double > ) {
      Double< T > B( b );
      return A + B;
   }
   else if constexpr( ! std::is_same_v< U, T > ) {
      T s1;
      T s2;
      T B = static_cast< T >( b );
      auto tsRes = two_sum( A[ 0 ], B );
      s1 = tsRes.sum;
      s2 = tsRes.error;
      s2 += A[ 1 ];
      auto qtsRes2 = quick_two_sum( s1, s2 );
      s1 = qtsRes2.sum;
      s2 = qtsRes2.error;
      return Double< T >( s1, s2 );
   }
   else {
      T s1;
      T s2;
      auto tsRes = two_sum( A[ 0 ], b );
      s1 = tsRes.sum;
      s2 = tsRes.error;
      s2 += A[ 1 ];
      auto qtsRes2 = quick_two_sum( s1, s2 );
      s1 = qtsRes2.sum;
      s2 = qtsRes2.error;
      return Double< T >( s1, s2 );
   }
}

template< typename T, typename U, std::enable_if_t< std::is_arithmetic_v< U > || std::is_same_v< U, Double< T > >, int > >
__cuda_callable__
constexpr
inline Double< T >
operator+( const U& b, const Double< T >& A )
{
   return A + b;
}

template< typename T >
__cuda_callable__
constexpr
inline Double< T >
operator+( const Double< T >& A, const Double< T >& B )
{
#ifndef ARITHMETICS_IEEE_ADD
   return Double< T >::sloppy_add( A, B );
#else
   return Double< T >::ieee_add( A, B );
#endif
}

//-----------------SUBS---------------

template< typename T >
template< typename U >
__cuda_callable__
constexpr
inline Double< T >&
Double< T >::operator-=( const U& a )
{
   if constexpr( std::is_same_v< T, float > && std::is_same_v< U, double > ) {
      Double< T > A( a );
      *this -= A;
      return *this;
   }
   else if constexpr( ! std::is_same_v< U, T > ) {
      T s1;
      T s2;
      T A = static_cast< T >( a );
      auto tdRes = two_diff( this->data[ 0 ], A );
      s1 = tdRes.sum;
      s2 = tdRes.error;
      s2 += this->data[ 1 ];

      auto qtsRes = quick_two_sum( s1, s2 );
      this->data[ 0 ] = qtsRes.sum;
      this->data[ 1 ] = qtsRes.error;
      return *this;
   }
   else {
      T s1;
      T s2;
      auto tdRes = two_diff( this->data[ 0 ], a );
      s1 = tdRes.sum;
      s2 = tdRes.error;
      s2 += this->data[ 1 ];
      auto qtsRes = quick_two_sum( s1, s2 );
      this->data[ 0 ] = qtsRes.sum;
      this->data[ 1 ] = qtsRes.error;
      return *this;
   }
}

template< typename T >
__cuda_callable__
constexpr
inline Double< T >&
Double< T >::operator-=( const Double< T >& A )
{
#ifndef ARITHMETICS_IEEE_ADD
   T s;
   T e;
   auto td = two_diff( this->data[ 0 ], A[ 0 ] );
   s = td.sum;
   e = td.error;
   e += this->data[ 1 ];
   e -= A[ 1 ];
   auto qtsRes = quick_two_sum( s, e );
   this->data[ 0 ] = qtsRes.sum;
   this->data[ 1 ] = qtsRes.error;
   return *this;
#else
   T s1, s2, t1, t2;
   auto td1 = two_diff( this->data[ 0 ], A[ 0 ] );
   s1 = td1.sum;
   s2 = td1.error;
   auto td2 = two_diff( this->data[ 1 ], A[ 1 ] );
   t1 = td2.sum;
   t2 = td2.error;
   s2 += t1;
   auto qtsRes = quick_two_sum( s1, s2 );
   s1 = qtsRes.sum;
   s2 = qtsRes.error;
   s2 += t2;
   auto qtsRes2 = quick_two_sum( s1, s2 );
   this->data[ 0 ] = qtsRes2.sum;
   this->data[ 1 ] = qtsRes2.error;
   return *this;
#endif
}

template< typename T, typename U, std::enable_if_t< std::is_arithmetic_v< U > || std::is_same_v< U, Double< T > >, int > >
__cuda_callable__
constexpr
inline Double< T >
operator-( const Double< T >& A, const U& b )
{
   if constexpr( std::is_same_v< T, float > && std::is_same_v< U, double > ) {
      Double< T > B( b );
      return A - B;
   }
   else if constexpr( ! std::is_same_v< U, T > ) {
      T s1;
      T s2;
      T B = static_cast< T >( b );
      auto td = two_diff( A[ 0 ], B );
      s1 = td.sum;
      s2 = td.error;
      s2 += A[ 1 ];
      auto qtsRes = quick_two_sum( s1, s2 );
      return Double< T >( qtsRes.sum, qtsRes.error );
   }
   else {
      T s1;
      T s2;
      auto td = two_diff( A[ 0 ], b );
      s1 = td.sum;
      s2 = td.error;
      s2 += A[ 1 ];
      auto qtsRes = quick_two_sum( s1, s2 );
      return Double< T >( qtsRes.sum, qtsRes.error );
   }
}

template< typename T >
__cuda_callable__
constexpr
inline Double< T >
operator-( const Double< T >& A, const Double< T >& B )
{
#ifndef ARITHMETICS_IEEE_ADD
   T s;
   T e;
   auto td = two_diff( A[ 0 ], B[ 0 ] );
   s = td.sum;
   e = td.error;
   e += A[ 1 ];
   e -= B[ 1 ];
   auto qtsRes = quick_two_sum( s, e );
   return Double< T >( qtsRes.sum, qtsRes.error );
#else
   T s1, s2, t1, t2;
   auto td1 = two_diff( A[ 0 ], B[ 0 ] );
   s1 = td1.sum;
   s2 = td1.error;
   auto td2 = two_diff( A[ 1 ], B[ 1 ] );
   t1 = td2.sum;
   t2 = td2.error;
   s2 += t1;
   auto qtsRes = quick_two_sum( s1, s2 );
   s1 = qtsRes.sum;
   s2 = qtsRes.error;
   s2 += t2;
   auto qtsRes2 = quick_two_sum( s1, s2 );
   s1 = qtsRes2.sum;
   s2 = qtsRes2.error;
   return Double< T >( s1, s2 );
#endif
}

template< typename T, typename U, std::enable_if_t< std::is_arithmetic_v< U > || std::is_same_v< U, Double< T > >, int > >
__cuda_callable__
constexpr
inline Double< T >
operator-( const U& b, const Double< T >& A )
{
   return -A + b;
}

template< typename T >
inline __cuda_callable__
constexpr
Double< T >
Double< T >::operator-() const
{
   return Double< T >( -this->data[ 0 ], -this->data[ 1 ] );
}

//-----------------MULT---------------

template< typename T >
template< typename U >
__cuda_callable__
constexpr
inline Double< T >&
Double< T >::operator*=( const U& a )
{
   if constexpr( std::is_same_v< T, float > && std::is_same_v< U, double > ) {
      Double< T > A( a );
      *this *= A;
      return *this;
   }
   else if constexpr( ! std::is_same_v< U, T > ) {
      T p1;
      T p2;
      T A = static_cast< T >( a );
      auto tp = two_prod( data[ 0 ], A);
      p1 = tp.sum;
      p2 = tp.error;
      p2 += data[ 1 ] * A;
      auto qtsRes = quick_two_sum( p1, p2 );
      this->data[ 0 ] = qtsRes.sum;
      this->data[ 1 ] = qtsRes.error;
      return *this;
   }
   else {
      T p1;
      T p2;
      auto tp = two_prod( data[ 0 ], a);
      p1 = tp.sum;
      p2 = tp.error;
      p2 += data[ 1 ] * a;
      auto qtsRes = quick_two_sum( p1, p2 );
      this->data[ 0 ] = qtsRes.sum;
      this->data[ 1 ] = qtsRes.error;
      return *this;
   }
}

template< typename T >
__cuda_callable__
constexpr
inline Double< T >&
Double< T >::operator*=( const Double< T >& A )
{
   T p1;
   T p2;
   auto tp = two_prod( this->data[ 0 ], A[ 0 ] );
   p1 = tp.sum;
   p2 = tp.error;
   p2 += A[ 1 ] * this->data[ 0 ];
   p2 += A[ 0 ] * this->data[ 1 ];

   auto qtsRes = quick_two_sum( p1, p2 );
   this->data[ 0 ] = qtsRes.sum;
   this->data[ 1 ] = qtsRes.error;
   return *this;
}

template< typename T, typename U, std::enable_if_t< std::is_arithmetic_v< U > || std::is_same_v< U, Double< T > >, int > >
__cuda_callable__
constexpr
inline Double< T >
operator*( const Double< T >& A, const U& b )
{
   if constexpr( std::is_same_v< T, float > && std::is_same_v< U, double > ) {
      Double< T > B( b );
      return A * B;
   }
   else if constexpr( ! std::is_same_v< U, T > ) {
      T p1;
      T p2;
      T B = static_cast< T >( b );
      auto tp = two_prod( A[ 0 ], B );
      p1 = tp.sum;
      p2 = tp.sum;
      p2 += A[ 1 ] * B;
      auto qtsRes = quick_two_sum( p1, p2 );
      return Double< T >( qtsRes.sum, qtsRes.error );
   }
   else {
      T p1;
      T p2;
      auto tp = two_prod( A[ 0 ], b );
      p1 = tp.sum;
      p2 = tp.error;
      p2 += ( A[ 1 ] * b );
      auto qtsRes = quick_two_sum( p1, p2 );
      return Double< T >( qtsRes.sum, qtsRes.error );
   }
}

template< typename T >
__cuda_callable__
constexpr
inline Double< T >
operator*( const Double< T >& A, const Double< T >& B )
{
   T p1;
   T p2;

   auto tp = two_prod( A[ 0 ], B[ 0 ] );
   p1 = tp.sum;
   p2 = tp.error;
   p2 += ( A[ 0 ] * B[ 1 ] + A[ 1 ] * B[ 0 ] );
   auto qtsRes = quick_two_sum( p1, p2 );
   return Double< T >( qtsRes.sum, qtsRes.error );
}

template< typename T, typename U, std::enable_if_t< std::is_arithmetic_v< U > || std::is_same_v< U, Double< T > >, int > >
__cuda_callable__
constexpr
inline Double< T >
operator*( const U& b, const Double< T >& A )
{
   return A * b;
}

//-----------------DIVISION---------------

template< typename T >
template< typename U >
__cuda_callable__
constexpr
inline Double< T >&
Double< T >::operator/=( const U& a )
{
   *this = *this / a;
   return *this;
}

template< typename T >
__cuda_callable__
constexpr
inline Double< T >&
Double< T >::operator/=( const Double< T >& A )
{
   *this = *this / A;
   return *this;
}

template< typename T, typename U, std::enable_if_t< std::is_arithmetic_v< U > || std::is_same_v< U, Double< T > >, int > >
__cuda_callable__
constexpr
inline Double< T >
operator/( const Double< T >& A, const U& b )
{
   if constexpr( std::is_same_v< T, float > && std::is_same_v< U, double > ) {
      Double< T > B( b );
      return A / B;
   }
   else if constexpr( ! std::is_same_v< U, T > ) {
      T q1;
      T q2;
      T p1;
      T p2;
      T s;
      T e;
      Double< T > r;

      T B = static_cast< T >( b );
      q1 = A[ 0 ] / B;

      auto tp = two_prod( q1, B);
      p1 = tp.sum;
      p2 = tp.error;
      auto td = two_diff( A[ 0 ], p1 );
      s = td.sum;
      e = td.error;
      e += A[ 1 ];
      e -= p2;

      q2 = ( s + e ) / B;

      auto qtsRes = quick_two_sum( q1, q2 );
      r[ 0 ] = qtsRes.sum;
      r[ 1 ] = qtsRes.error;
      return r;
   }
   else {
      T q1;
      T q2;
      T p1;
      T p2;
      T s;
      T e;
      Double< T > r;

      q1 = A[ 0 ] / b;

      auto tp = two_prod( q1, b );
      p1 = tp.sum;
      p2 = tp.error;
      auto td = two_diff( A[ 0 ], p1 );
      s = td.sum;
      e = td.error;
      e += A[ 1 ];
      e -= p2;

      q2 = ( s + e ) / b;

      auto qtsRes = quick_two_sum( q1, q2 );
      r[ 0 ] = qtsRes.sum;
      r[ 1 ] = qtsRes.error;
      return r;
   }
}

template< typename T >
__cuda_callable__
constexpr
Double< T >
Double< T >::sloppy_div( const Double< T >& A, const Double< T >& B )
{
   T s1;
   T s2;
   T q1;
   T q2;

   q1 = A[ 0 ] / B[ 0 ]; /* approximate quotient */

   Double< T > r = B * q1; /* compute  this - q1 * dd */
   auto td = two_diff( A[ 0 ], r[ 0 ] );
   s1 = td.sum;
   s2 = td.error;
   s2 -= r[ 1 ];
   s2 += A[ 1 ];

   /* get next approximation */
   q2 = ( s1 + s2 ) / B[ 0 ];

   /* renormalize */
   auto qtsRes = quick_two_sum( q1, q2 );
   r[ 0 ] = qtsRes.sum;
   r[ 1 ] = qtsRes.error;
   return r;
}

template< typename T >
__cuda_callable__
constexpr
Double< T >
Double< T >::accurate_div( const Double< T >& A, const Double< T >& B )
{
   T q1;
   T q2;
   T q3;

   q1 = A[ 0 ] / B[ 0 ]; /* approximate quotient */

   Double< T > r = A - q1 * B;

   q2 = r[ 0 ] / B[ 0 ];
   r -= ( q2 * B );

   q3 = r[ 0 ] / B[ 0 ];

   auto qtsRes = quick_two_sum( q1, q2 );
   q1 = qtsRes.sum;
   q2 = qtsRes.error;

   // r = Double<T>(q1, q2) + q3;
   return Double< T >( q1, q2 ) + q3;
}

template< typename T >
__cuda_callable__
constexpr
inline Double< T >
operator/( const Double< T >& A, const Double< T >& B )
{
#ifdef ARITHMETICS_SLOPPY_DIV
   return Double< T >::sloppy_div( A, B );
#else
   return Double< T >::accurate_div( A, B );
#endif
}

template< typename T, typename U, std::enable_if_t< std::is_arithmetic_v< U > || std::is_same_v< U, Double< T > >, int > >
__cuda_callable__
constexpr
inline Double< T >
operator/( const U& b, const Double< T >& A )
{
   return Double< T >( b ) / A;
}

//-----------------EQUALITY-----------------
template< typename T, typename U, std::enable_if_t< std::is_arithmetic_v< U > || std::is_same_v< U, Double< T > >, int > >
__cuda_callable__
constexpr
inline bool
operator==( const Double< T >& A, const U& b )
{
   if constexpr( std::is_same_v< T, float > && std::is_same_v< U, double > ) {
      Double< T > B( b );
      return A == B;
   }
   else {
      return A[ 0 ] == b && A[ 1 ] == 0;
   }
}

template< typename T, typename U, std::enable_if_t< std::is_arithmetic_v< U > || std::is_same_v< U, Double< T > >, int > >
__cuda_callable__
constexpr
inline bool
operator==( const U& a, const Double< T >& B )
{
   return B == a;
}

template< typename T >
__cuda_callable__
constexpr
inline bool
operator==( const Double< T >& A, const Double< T >& B )
{
   return A[ 0 ] == B[ 0 ] && A[ 1 ] == B[ 1 ];
}

//LESS OR EQUAL TO

template< typename T, typename U, std::enable_if_t< std::is_arithmetic_v< U > || std::is_same_v< U, Double< T > >, int > >
__cuda_callable__
constexpr
inline bool
operator<=( const Double< T >& A, const U& b )
{
   if constexpr( std::is_same_v< T, float > && std::is_same_v< U, double > ) {
      Double< T > B( b );
      return A <= B;
   }
   else {
      return A[ 0 ] < b || ( A[ 0 ] == b && A[ 1 ] <= 0.0F );
   }
}

template< typename T, typename U, std::enable_if_t< std::is_arithmetic_v< U > || std::is_same_v< U, Double< T > >, int > >
__cuda_callable__
constexpr
inline bool
operator<=( const U& a, const Double< T >& B )
{
   return B <= a;
}

template< typename T >
__cuda_callable__
constexpr
inline bool
operator<=( const Double< T >& A, const Double< T >& B )
{
   return A[ 0 ] < B[ 0 ] || ( A[ 0 ] == B[ 0 ] && A[ 1 ] <= B[ 1 ] );
}

//GREATER OR EQUAL

template< typename T, typename U, std::enable_if_t< std::is_arithmetic_v< U > || std::is_same_v< U, Double< T > >, int > >
__cuda_callable__
constexpr
inline bool
operator>=( const Double< T >& A, const U& b )
{
   if constexpr( std::is_same_v< T, float > && std::is_same_v< U, double > ) {
      Double< T > B( b );
      return A >= B;
   }
   else {
      return A[ 0 ] > b || ( A[ 0 ] == b && A[ 1 ] >= 0.0F );
   }
}

template< typename T, typename U, std::enable_if_t< std::is_arithmetic_v< U > || std::is_same_v< U, Double< T > >, int > >
__cuda_callable__
constexpr
inline bool
operator>=( const U& a, const Double< T >& B )
{
   return B >= a;
}

template< typename T >
__cuda_callable__
constexpr
inline bool
operator>=( const Double< T >& A, const Double< T >& B )
{
   return A[ 0 ] > B[ 0 ] || ( A[ 0 ] == B[ 0 ] && A[ 1 ] >= B[ 1 ] );
}

//LESS THAN

template< typename T, typename U, std::enable_if_t< std::is_arithmetic_v< U > || std::is_same_v< U, Double< T > >, int > >
__cuda_callable__
constexpr
inline bool
operator<( const Double< T >& A, const U& b )
{
   if constexpr( std::is_same_v< T, float > && std::is_same_v< U, double > ) {
      Double< T > B( b );
      return A <= B;
   }
   else {
      return A[ 0 ] < b || ( A[ 0 ] == b && A[ 1 ] < 0.0F );
   }
}

template< typename T, typename U, std::enable_if_t< std::is_arithmetic_v< U > || std::is_same_v< U, Double< T > >, int > >
__cuda_callable__
constexpr
inline bool
operator<( const U& a, const Double< T >& B )
{
   return B > a;
}

template< typename T >
__cuda_callable__
constexpr
inline bool
operator<( const Double< T >& A, const Double< T >& B )
{
   return A[ 0 ] < B[ 0 ] || ( A[ 0 ] == B[ 0 ] && A[ 1 ] < B[ 1 ] );
}

//GREATER THAN

template< typename T, typename U, std::enable_if_t< std::is_arithmetic_v< U > || std::is_same_v< U, Double< T > >, int > >
__cuda_callable__
constexpr
inline bool
operator>( const Double< T >& A, const U& b )
{
   if constexpr( std::is_same_v< T, float > && std::is_same_v< U, double > ) {
      Double< T > B( b );
      return A > B;
   }
   else {
      return A[ 0 ] > b || ( A[ 0 ] == b && A[ 1 ] > 0.0F );
   }
}

template< typename T, typename U, std::enable_if_t< std::is_arithmetic_v< U > || std::is_same_v< U, Double< T > >, int > >
__cuda_callable__
constexpr
inline bool
operator>( const U& a, const Double< T >& B )
{
   return B < a;
}

template< typename T >
__cuda_callable__
constexpr
inline bool
operator>( const Double< T >& A, const Double< T >& B )
{
   return A[ 0 ] > B[ 0 ] || ( A[ 0 ] == B[ 0 ] && A[ 1 ] > 0.0F );
}

//NOT EQUAL

template< typename T, typename U, std::enable_if_t< std::is_arithmetic_v< U > || std::is_same_v< U, Double< T > >, int > >
__cuda_callable__
constexpr
inline bool
operator!=( const Double< T >& A, const U& b )
{
   if constexpr( std::is_same_v< T, float > && std::is_same_v< U, double > ) {
      Double< T > B( b );
      return A != B;
   }
   else {
      return A[ 0 ] != b || A[ 1 ] != 0.0F;
   }
}

template< typename T, typename U, std::enable_if_t< std::is_arithmetic_v< U > || std::is_same_v< U, Double< T > >, int > >
__cuda_callable__
constexpr
inline bool
operator!=( const U& a, const Double< T >& B )
{
   return B != a;
}

template< typename T >
__cuda_callable__
constexpr
inline bool
operator!=( const Double< T >& A, const Double< T >& B )
{
   return A[ 0 ] != B[ 0 ] || ( A[ 0 ] == B[ 0 ] && A[ 1 ] != 0.0F );
}

//MIN / MAX

template< typename T, typename U, std::enable_if_t< std::is_arithmetic_v< U > || std::is_same_v< U, Double< T > >, int > >
__cuda_callable__
constexpr
Double< T >
min( const Double< T >& a, const U& b )
{
   if( a < b )
      return a;
   else
      return b;
}

template< typename T, typename U, std::enable_if_t< std::is_arithmetic_v< U > || std::is_same_v< U, Double< T > >, int > >
__cuda_callable__
constexpr
Double< T >
min( const U& a, const Double< T >& b )
{
   if( a < b )
      return a;
   else
      return b;
}

template< typename T, typename U >
__cuda_callable__
constexpr
Double< std::common_type_t< T, U > >
min( const Double< T >& a, const Double< U >& b )
{
   if( a < b )
      return a;
   else
      return b;
}

template< typename T, typename U, std::enable_if_t< std::is_arithmetic_v< U > || std::is_same_v< U, Double< T > >, int > >
__cuda_callable__
constexpr
Double< T >
max( const Double< T >& a, const U& b )
{
   if( a < b )
      return b;
   else
      return a;
}

template< typename T, typename U, std::enable_if_t< std::is_arithmetic_v< U > || std::is_same_v< U, Double< T > >, int > >
__cuda_callable__
constexpr
Double< T >
max( const U& a, const Double< T >& b )
{
   if( a < b )
      return b;
   else
      return a;
}

template< typename T, typename U >
__cuda_callable__
constexpr
Double< std::common_type_t< T, U > >
max( const Double< T >& a, const Double< U >& b )
{
   if( a < b )
      return b;
   else
      return a;
}

//-----------------TRANSCENDENTAL-------------------

//SQR AND NPOWER

template< typename T >
__cuda_callable__
constexpr
inline Double< T >
sqr( const Double< T >& A )
{
   T p1;
   T p2;
   auto ts = two_sqr( A[ 0 ] );
   p1 = ts.sum;
   p2 = ts.error;
   p2 += 2.0F * A[ 0 ] * A[ 1 ];
   p2 += A[ 1 ] * A[ 1 ];
   auto qtsRes = quick_two_sum( p1, p2 );
   return Double< T >( qtsRes.sum, qtsRes.error );
}

template< typename T, typename U, std::enable_if_t< std::is_arithmetic_v< U > || std::is_same_v< U, Double< T > >, int > >
__cuda_callable__
constexpr
inline Double< T >
sqr( const U& a )
{
   if constexpr( std::is_same_v< T, float > && std::is_same_v< U, double > ) {
      Double< T > B( a );
      return sqr( B );
   }
   else {
      T p1;
      T p2;
      auto ts = two_sqr( a);
      p1 = ts.sum;
      p2 = ts.error;
      return Double< T >( p1, p2 );
   }
}

//TODO: pow to double need log()

template< typename T >
__cuda_callable__
constexpr
inline Double< T >
npwr( const Double< T >& A, int n )
{
   if( n == 0 ) {
      if( A.is_zero() ) {
         Double< T >::error( "(Double<T>::npwr): Invalid argument." );
         return Double< T >::_nan();
      }
      return 1.0F;
   }

   Double< T > r = A;
   Double< T > s = 1.0F;
   int N = std::abs( n );

   if( N > 1 ) {
      /* Use binary exponentiation */
      while( N > 0 ) {
         if( N % 2 == 1 ) {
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

   /* Compute the reciprocal if n is negative. */
   if( n < 0 )
      return 1.0F / s;

   return s;
}

//SQRT AND NROOT
template< typename T >
__cuda_callable__
constexpr
inline Double< T >
sqrt( const Double< T >& A )
{
   /* Strategy:  Use Karp's trick:  if x is an approximation
      to sqrt(a), then

         sqrt(a) = a*x + [a - (a*x)^2] * x / 2   (approx)

      The approximation is accurate to twice the accuracy of x.
      Also, the multiplication (a*x) and [-]*x can be done with
      only half the precision.
   */

   if( A.is_zero() )
      return 0.0F;

   if( A.is_negative() ) {
      Double< T >::error( "(Double<T>::sqrt): Negative argument." );
      return Double< T >::_nan();
   }

   T x = 1.0F / std::sqrt( A[ 0 ] );
   T ax = A[ 0 ] * x;
   return Double< T >::add( ax, ( A - sqr< T, T >( ax ) )[ 0 ] * ( x * 0.5F ) );
}

/* Computes the square root of a U d in Double<T> precision.
   NOTE: d must not be negative.                                   */
template< typename T, typename U, std::enable_if_t< std::is_arithmetic_v< U > || std::is_same_v< U, Double< T > >, int > >
__cuda_callable__
constexpr
inline Double< T >
sqrt( U d )
{
   return sqrt( Double< T >( static_cast< double >( d ) ) );
}

/* Computes the n-th root of the Double<T> number A.
   NOTE: n must be a positive integer.
   NOTE: If n is even, then A must not be negative.  */
template< typename T >
__cuda_callable__
constexpr
inline Double< T >
nroot( const Double< T >& A, int n )
{
   //BUGGY SO hot fix

   Double< T > N( 1 / static_cast< double >( n ) );
   return pow( A, N );

   /* Strategy:  Use Newton iteration for the function

           f(x) = x^(-n) - a

      to find its root a^{-1/n}.  The iteration is thus

           x' = x + x * (1 - a * x^n) / n

      which converges quadratically.  We can then find
     a^{1/n} by taking the reciprocal.
   */

   /* if (n <= 0) {
       Double<T>::error("(Double<T>::nroot): N must be positive.");
       return Double<T>::_nan();
    }

    if (n%2 == 0 && A.is_negative()) {
       Double<T>::error("(Double<T>::nroot): Negative argument.");
       return Double<T>::_nan();
    }

    if (n == 1) {
       return A;
    }
    if (n == 2) {
       return sqrt(A);
    }

    if (A.is_zero())
       return 0.0F;

    //Note  a^{-1/n} = exp(-log(a)/n)
    Double<T> r = abs(A);
    Double<T> x = std::exp(-std::log(r[0]) / n);

    // Perform Newton's iteration.
    x += x * (1.0F - r * npwr(x, n)) / static_cast<T>(n);
    if (A[0] < 0.0F)
       x = -x;
    return 1.0F/x;*/
}

template< typename T >
__cuda_callable__
constexpr
Double< T >
pow( const Double< T >& A, const Double< T >& B )
{
   return exp( B * log( A ) );
}

template< typename T >
__cuda_callable__
constexpr
Double< T >
pow( const Double< T >& A, const int n )
{
   return npwr( A, n );
}

template< typename T >
__cuda_callable__
constexpr
inline Double< T >
operator^( const Double< T >& A, const int n )
{
   return npwr( A, n );
}

template< typename T >
__cuda_callable__
constexpr
inline Double< T >
operator^( const Double< T >& A, const Double< T >& B )
{
   return pow( A, B );
}
// EXP AND LOG

template< typename T >
__cuda_callable__
constexpr
Double< T >
exp( const Double< T >& A )
{
   /* Strategy:  We first reduce the size of x by noting that

           exp(kr + m * log(2)) = 2^m * exp(r)^k

      where m and k are integers.  By choosing m appropriately
      we can make |kr| <= log(2) / 2 = 0.347.  Then exp(r) is
      evaluated using the familiar Taylor series.  Reducing the
      argument substantially speeds up the convergence.       */

   const T k = 512.0F;
   const T inv_k = 1.0F / k;

   if constexpr( std::is_same_v< T, double > ) {
      if( A[ 0 ] <= -709.0F )
         return 0.0F;
   }
   else if constexpr( std::is_same_v< T, float > ) {
      if( A[ 0 ] <= -88.0F )
         return 0.0F;
   }

   if constexpr( std::is_same_v< T, double > ) {
      if( A[ 0 ] >= 709.0F )
         return Double< T >::_inf();
   }
   else if constexpr( std::is_same_v< T, float > ) {
      if( A[ 0 ] >= 88.0F )
         return Double< T >::_inf();
   }

   if( A.is_zero() )
      return 1.0F;

   if( A.is_one() )
      return Double< T >::_e();

   T m = std::floor( A[ 0 ] / Double< T >::_log2()[ 0 ] + 0.5F );
   Double< T > r = mul_pwr2( A - Double< T >::_log2() * m, inv_k );
   Double< T > s;
   Double< T > t;
   Double< T > p;

   p = sqr( r );
   constexpr T multFact = 0.5F;
   s = r + mul_pwr2( p, multFact );
   p *= r;
   t = p * Double< T >::_inv_factor( 0 );

   int i = 0;
   do {
      s += t;
      p *= r;
      ++i;
      t = p * Double< T >::_inv_factor( i );
   } while( std::abs( to_T( t ) ) > inv_k * Double< T >::_eps() && i < 5 );  //Taylor series loop

   s += t;

   constexpr T multFact2 = 2.0F;
   s = mul_pwr2( s, multFact2 ) + sqr( s );
   s = mul_pwr2( s, multFact2 ) + sqr( s );
   s = mul_pwr2( s, multFact2 ) + sqr( s );
   s = mul_pwr2( s, multFact2 ) + sqr( s );
   s = mul_pwr2( s, multFact2 ) + sqr( s );
   s = mul_pwr2( s, multFact2 ) + sqr( s );
   s = mul_pwr2( s, multFact2 ) + sqr( s );
   s = mul_pwr2( s, multFact2 ) + sqr( s );
   s = mul_pwr2( s, multFact2 ) + sqr( s );  //because of k = 512.0 = 2^9 todo look into k=32/64
   s += 1.0F;

   return ldexp( s, static_cast< int >( m ) );
}

template< typename T >
__cuda_callable__
constexpr
Double< T >
log( const Double< T >& A )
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

      Only one iteration is needed, since Newton's iteration
      approximately doubles the number of digits per iteration. */

   if( A.is_one() ) {
      return 0.0F;
   }

   if( A[ 0 ] <= 0.0F ) {
      Double< T >::error( "(Double<T>::log): Non-positive argument." );
      return Double< T >::_nan();
   }

   Double< T > X = std::log( A[ 0 ] ); /* Initial approximation */

   X = X + A * exp( -X ) - 1.0F;
   return X;
}

template< typename T >
__cuda_callable__
constexpr
Double< T >
log10( const Double< T >& A )
{
   return log( A ) / Double< T >::_log10();
}

//-----------------CHECKS-------------------

template< typename T >
__cuda_callable__
void
Double< T >::error( const char* msg )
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
constexpr
inline bool
Double< T >::is_zero() const
{
   return data[ 0 ] == 0.0F;
}

template< typename T >
__cuda_callable__
constexpr
inline bool
Double< T >::is_one() const
{
   return data[ 0 ] == 1.0F && data[ 1 ] == 0.0F;
}

template< typename T >
__cuda_callable__
constexpr
inline bool
Double< T >::is_positive() const
{
   return data[ 0 ] > 0.0F;
}

template< typename T >
__cuda_callable__
constexpr
inline bool
Double< T >::is_negative() const
{
   return data[ 0 ] < 0.0F;
}

template< typename T >
__cuda_callable__
constexpr
inline bool
Double< T >::is_nan() const
{
   return std::isnan( this->data[ 0 ] ) || std::isnan( this->data[ 1 ] );
}

template< typename T >
__cuda_callable__
constexpr
inline bool
Double< T >::is_inf() const
{
   return std::isinf( this->data[ 0 ] ) || std::isinf( this->data[ 1 ] );
}

template< typename T >
__cuda_callable__
constexpr
inline Double< T >
abs( const Double< T >& A )
{
   return ( A[ 0 ] < 0.0F ) ? -A : A;
}

template<typename T>
__cuda_callable__
constexpr Double< T >
inv(const Double< T >& A )
{
   return(1.0f/A);
}

//----------------HELP FUNCTIONS------------------

template< typename T >
__cuda_callable__
constexpr
inline T
to_T( const Double< T >& A )
{
   return A[ 0 ];
}

template< typename T >
__cuda_callable__
constexpr
inline int
to_int( const Double< T >& A )
{
   if constexpr( std::is_same_v< T, double > ) {
      return static_cast< int >( A[ 0 ] );
   }
   else if constexpr( std::is_same_v< T, float > ) {
      return static_cast< int >( A[ 0 ] ) + static_cast< int >( A[ 1 ] );
   }
}

// Double<T> * (2.0 ^ exp)
template< typename T >
__cuda_callable__
constexpr
Double< T >
ldexp( const Double< T >& A, int exp )
{
   return Double< T >( std::ldexp( A[ 0 ], exp ), std::ldexp( A[ 1 ], exp ) );
}

// Double<T> * double,  where double is a power of 2.
template< typename T >
__cuda_callable__
constexpr
Double< T >
mul_pwr2( const Double< T >& A, T b )
{
   return Double< T >( A[ 0 ] * b, A[ 1 ] * b );
}

template< typename T >
__cuda_callable__
constexpr
inline Double< T >
floorD( const Double< T >& A )
{
   T hi = std::floor( A[ 0 ] );
   T lo = 0.0F;

   if( hi == A[ 0 ] ) {
      lo = std::floor( A[ 1 ] );
      auto qtsRes = quick_two_sum( hi, lo );
      hi = qtsRes.sum;
      lo = qtsRes.error;
   }

   return Double< T >( hi, lo );
}

template< typename T >
__cuda_callable__
constexpr
inline Double< T >
ceilD( const Double< T >& A )
{
   T hi = std::ceil( A[ 0 ] );
   T lo = 0.0F;

   if( hi == A[ 0 ] ) {
      lo = std::ceil( A[ 1 ] );
      auto qtsRes = quick_two_sum( hi, lo );
      hi = qtsRes.sum;
      lo = qtsRes.error;
   }

   return Double< T >( hi, lo );
}

template< typename T >
__cuda_callable__
constexpr
int
floor( const Double< T >& A )
{
   return to_int( floorD( A ) );
}

template< typename T >
__cuda_callable__
constexpr
int
ceil( const Double< T >& A )
{
   return to_int( ceilD( A ) );
}

template< typename T >
__cuda_callable__
constexpr Double< T >::operator T() const
{
   return data[ 0 ];
}

/*template< typename T >
inline __cuda_callable__
void
zeroDouble( T* d )
{
   d[ 0 ] = 0.0F;
   d[ 1 ] = 0.0F;
}*/

template< typename T >
__cuda_callable__
constexpr
inline Double< T >
nint( const Double< T >& A )
{
   double hi = nint( A[ 0 ] );
   double lo;

   if( hi == A[ 0 ] ) {
      /* High word is an integer already.  Round the low word.*/
      lo = nint( A[ 1 ] );

      /* Renormalize. This is needed if x[0] = some integer, x[1] = 1/2.*/
      auto qtsRes = quick_two_sum( hi, lo );
      hi = qtsRes.sum;
      lo = qtsRes.error;
   }
   else {
      /* High word is not an integer. */
      lo = 0.0;
      if( std::abs( hi - A[ 0 ] ) == 0.5 && A[ 1 ] < 0.0 ) {
         /* There is a tie in the high word, consult the low word
            to break the tie. */
         hi -= 1.0; /* NOTE: This does not cause INEXACT. */
      }
   }

   return Double< T >( hi, lo );
}

template< typename T, typename U , std::enable_if_t< std::is_arithmetic_v< U > , int > >
inline __cuda_callable__
constexpr rne< U >
split( T value )
{
   U high;
   U low;
   if constexpr( std::is_same_v< T, double > ) {
      U temp;
      if( value > DOUBLE_SPLIT_THRESH || value < -DOUBLE_SPLIT_THRESH ) {
         value *= 3.7252902984619140625e-09;  // 2^-28 std::numlims
         temp = DOUBLE_SPLITTER * value;
         high = temp - ( temp - value );
         low = value - high;
         high *= 268435456.0;  // 2^28
         low *= 268435456.0;   // 2^28
      }
      else {
         temp = DOUBLE_SPLITTER * value;
         high = temp - ( temp - value );
         low = value - high;
      }
      return { high, low };
   }
   else if constexpr( std::is_same_v< T, float > ) {
      U temp;
      if( value > FLOAT_SPLIT_THRESH || value < -FLOAT_SPLIT_THRESH ) {
         value *= 1.220703125e-04F;  // 2^-13
         temp = FLOAT_SPLITTER * value;
         high = temp - ( temp - value );
         low = value - high;
         high *= 8192.0F;  // 2^13
         low *= 8192.0F;   // 2^13
      }
      else {
         temp = FLOAT_SPLITTER * value;
         high = temp - ( temp - value );
         low = value - high;
      }
      return { high, low };
   }
   //TODO: HALF
}

template< typename T >
__cuda_callable__
constexpr inline rne< T >
quick_two_sum( T a, T b )
{
   T s = a + b;
   T err = b - ( s - a );
   return { s, err };
}

template< typename T >
__cuda_callable__
constexpr inline rne< T >
quick_two_diff( T a, T b )
{
   T s = a - b;
   T err = ( a - s ) - b;
   return { s, err };
}

template< typename T >
__cuda_callable__
constexpr inline rne< T >
two_sum( T a, T b )
{
   T s = a + b;
   T bb = s - a;
   T err = ( a - ( s - bb ) ) + ( b - bb );
   return { s, err };
}

template< typename T >
__cuda_callable__
constexpr inline rne< T >
two_diff( T a, T b )
{
   T s = a - b;
   T bb = s - a;
   T err = ( a - ( s - bb ) ) - ( b + bb );
   return { s, err };
}

template< typename T >
__cuda_callable__
constexpr inline rne< T >
two_prod( T a, T b)
{
   T a_hi;
   T a_lo;
   T b_hi;
   T b_lo;
   T p = a * b;
   auto sp = split( a );
   a_hi = sp.sum;
   a_lo = sp.error;
   auto sp2 = split( b );
   b_hi = sp2.sum;
   b_lo = sp2.error;
   T err = ( ( a_hi * b_hi - p ) + a_hi * b_lo + a_lo * b_hi ) + a_lo * b_lo;
   return {p,err};
}

template< typename T >
__cuda_callable__
constexpr rne< T >
two_sqr( T a)
{
   T hi;
   T lo;
   T q = a * a;
   auto sp = split( a );
   hi = sp.sum;
   lo = sp.error;
   T err = ( ( hi * hi - q ) + 2.0F * hi * lo ) + lo * lo;
   return {q, err};
}

template< typename T >
__cuda_callable__
inline constexpr  T
nint( T d )
{
   if( d == std::floor( d ) )
      return d;
   return std::floor( d + 0.5F );
}

template< typename T >
__cuda_callable__
inline constexpr T
aint( T d )
{
   return ( d >= 0.0F ) ? std::floor( d ) : std::ceil( d );
}

}  // namespace TNL::Arithmetics

#endif  //TNL_Arithmetics_DOUBLE_HPP
