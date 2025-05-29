//
// Created by stloufra on 4/13/25.
//

#ifndef DOUBLEGONIO_H
#define DOUBLEGONIO_H
#include "Double.h"

#pragma once

namespace TNL::Arithmetics {

template< typename T >
struct twoD
{
   Double< T > first;
   Double< T > second;
};

//#define DEBUG
/* Computes sin(a) using Taylor series.
   Assumes |a| <= pi/32.                           */
template< typename T >
__cuda_callable__
constexpr static Double< T >
sin_taylor( const Double< T >& a )
{
   const T thresh = 0.5f * std::abs( to_T( a ) ) * Double< T >::_eps();
   Double< T > r;
   Double< T > s;
   Double< T > t;
   Double< T > x;

   if( a.is_zero() ) {
      return 0.0f;
   }

   int i = 0;
   x = -sqr( a );
   s = a;
   r = a;
   do {
      r *= x;
      t = r * Double< T >( Double< T >::_inv_factor( i )[ 0 ], Double< T >::_inv_factor( i )[ 1 ] );
      s += t;
      i += 2;
   } while( i < 15 && std::abs( to_T( t ) ) > thresh );
#ifdef DEBUG
   printf( "sin_taylor( %e ) = %e, A should be less then %e\n", to_T( a ), to_T( s ), to_T( Double< T >::_pi16() / 2 ) );
#endif

   return s;
}

template< typename T >
__cuda_callable__
constexpr static Double< T >
cos_taylor( const Double< T >& a )
{
   const T thresh = 0.5f * Double< T >::_eps();
   Double< T > r;
   Double< T > s;
   Double< T > t;
   Double< T > x;

   if( a.is_zero() ) {
      return 1.0;
   }

   x = -sqr( a );
   r = x;
   const T mul = 0.5f;
   s = 1.0f + mul_pwr2( r, mul );
   int i = 1;
   do {
      r *= x;
      t = r * Double< T >( Double< T >::_inv_factor( i )[ 0 ], Double< T >::_inv_factor( i )[ 1 ] );
      s += t;
      i += 2;
   } while( i < 15 && std::abs( to_T( t ) ) > thresh );

   return s;
}

template< typename T >
__cuda_callable__
constexpr static twoD< T >
sincos_taylor( const Double< T >& a )
{
   Double< T > sin_a;
   Double< T > cos_a;
   if( a.is_zero() ) {
      sin_a = 0.0f;
      cos_a = 1.0f;
      return { sin_a, cos_a };
   }

   sin_a = sin_taylor( a );
#ifdef DEBUG
   printf( "My sin_a = %e, its sqr %e, 1- sqr = %e\n", to_T( sin_a ), to_T( sqr( sin_a ) ), to_T( 1.0f - sqr( sin_a ) ) );
#endif
   cos_a = sqrt( 1.0f - sqr( sin_a ) );
#ifdef DEBUG
   printf( "Got here after sqrt().\n" );
#endif

   return { sin_a, cos_a };
}

template< typename T >
__cuda_callable__
constexpr Double< T >
sin( const Double< T >& A )
{
   /* Strategy.  To compute sin(x), we choose integers a, b so that

        x = s + a * (pi/2) + b * (pi/16)

      and |s| <= pi/32.  Using the fact that

        sin(pi/16) = 0.5 * sqrt(2 - sqrt(2 + sqrt(2)))

      we can compute sin(x) from sin(s), cos(s).  This greatly
      increases the convergence of the sine Taylor series. */

   if( A.is_zero() ) {
      return 0.0f;
   }

   // approximately reduce modulo 2*pi
   Double< T > z = nint( A / Double< T >::_2pi() );
   Double< T > r = A - Double< T >::_2pi() * z;

   // approximately reduce modulo pi/2 and then modulo pi/16.
   Double< T > t;
   T q = std::floor( r[ 0 ] / Double< T >::_pi2()[ 0 ] + 0.5f );
   t = r - Double< T >::_pi2() * q;
   const int j = static_cast< int >( q );
   q = std::floor( t[ 0 ] / Double< T >::_pi16()[ 0 ] + 0.5f );
   t -= Double< T >::_pi16() * q;
   const int k = static_cast< int >( q );
   const int abs_k = std::abs( k );

   if( j < -2 || j > 2 ) {
      Double< T >::error( "(Double<T>::sin): Cannot reduce modulo pi/2." );
      return Double< T >::_nan();
   }

   if( abs_k > 4 ) {
      Double< T >::error( "(Double<T>::sin): Cannot reduce modulo pi/16." );
      return Double< T >::_nan();
   }

   if( k == 0 ) {
      switch( j ) {
         case 0:
            return sin_taylor( t );
         case 1:
            return cos_taylor( t );
         case -1:
            return -cos_taylor( t );
         default:
            return -sin_taylor( t );
      }
   }
#ifdef DEBUG
   printf( "Got here.\n" );
#endif
   Double< T > u( Double< T >::cos_table( abs_k - 1 )[ 0 ], Double< T >::cos_table( abs_k - 1 )[ 1 ] );
   Double< T > v( Double< T >::sin_table( abs_k - 1 )[ 0 ], Double< T >::sin_table( abs_k - 1 )[ 1 ] );
   Double< T > sin_t;
   Double< T > cos_t;
   auto sct = sincos_taylor( t );
   sin_t = sct.first;
   cos_t = sct.second;
   if( j == 0 ) {
      if( k > 0 ) {
         r = u * sin_t + v * cos_t;
      }
      else {
         r = u * sin_t - v * cos_t;
      }
   }
   else if( j == 1 ) {
      if( k > 0 ) {
         r = u * cos_t - v * sin_t;
      }
      else {
         r = u * cos_t + v * sin_t;
      }
   }
   else if( j == -1 ) {
      if( k > 0 ) {
         r = v * sin_t - u * cos_t;
      }
      else if( k < 0 ) {
         r = -u * cos_t - v * sin_t;
      }
   }
   else {
      if( k > 0 ) {
         r = -u * sin_t - v * cos_t;
      }
      else {
         r = v * cos_t - u * sin_t;
      }
   }

   return r;
}

template< typename T >
__cuda_callable__
constexpr Double< T >
cos( const Double< T >& A )
{
   if( A.is_zero() ) {
      return 1.0f;
   }

   // approximately reduce modulo 2*pi
   Double< T > z = nint( A / Double< T >::_2pi() );
   Double< T > r = A - z * Double< T >::_2pi();

   // approximately reduce modulo pi/2 and then modulo pi/16
   Double< T > t;
   T q = std::floor( r[ 0 ] / Double< T >::_pi2()[ 0 ] + 0.5f );
   t = r - Double< T >::_pi2() * q;
   const int j = static_cast< int >( q );
   q = std::floor( t[ 0 ] / Double< T >::_pi16()[ 0 ] + 0.5f );
   t -= Double< T >::_pi16() * q;
   const int k = static_cast< int >( q );
   const int abs_k = std::abs( k );

   if( j < -2 || j > 2 ) {
      Double< T >::error( "(Double<T>::cos): Cannot reduce modulo pi/2." );
      return Double< T >::_nan();
   }

   if( abs_k > 4 ) {
      Double< T >::error( "(Double<T>::cos): Cannot reduce modulo pi/16." );
      return Double< T >::_nan();
   }

   if( k == 0 ) {
      switch( j ) {
         case 0:
            return cos_taylor( t );
         case 1:
            return -sin_taylor( t );
         case -1:
            return sin_taylor( t );
         default:
            return -cos_taylor( t );
      }
   }

   Double< T > sin_t;
   Double< T > cos_t;
   auto sct = sincos_taylor( t );
   sin_t = sct.first;
   cos_t = sct.second;
   Double< T > u( Double< T >::cos_table( abs_k - 1 )[ 0 ], Double< T >::cos_table( abs_k - 1 )[ 1 ] );
   Double< T > v( Double< T >::sin_table( abs_k - 1 )[ 0 ], Double< T >::sin_table( abs_k - 1 )[ 1 ] );

   if( j == 0 ) {
      if( k > 0 ) {
         r = u * cos_t - v * sin_t;
      }
      else {
         r = u * cos_t + v * sin_t;
      }
   }
   else if( j == 1 ) {
      if( k > 0 ) {
         r = -u * sin_t - v * cos_t;
      }
      else {
         r = v * cos_t - u * sin_t;
      }
   }
   else if( j == -1 ) {
      if( k > 0 ) {
         r = u * sin_t + v * cos_t;
      }
      else {
         r = u * sin_t - v * cos_t;
      }
   }
   else {
      if( k > 0 ) {
         r = v * sin_t - u * cos_t;
      }
      else {
         r = -u * cos_t - v * sin_t;
      }
   }

   return r;
}

template< typename T >
__cuda_callable__
constexpr Double< T >
tan( const Double< T >& A )
{
   Double< T > s;
   Double< T > c;
   auto sc = sincos( A );
   return sc.first / sc.second;
}

template< typename T >
__cuda_callable__
constexpr twoD< T >
sincos( const Double< T >& A )
{
   Double< T > sin_A;
   Double< T > cos_A;

   if( A.is_zero() ) {
      sin_A = 0.0f;
      cos_A = 1.0f;
      return { sin_A, cos_A };
   }

   // approximately reduce modulo 2*pi
   Double< T > z = nint( A / Double< T >::_2pi() );
   Double< T > r = A - Double< T >::_2pi() * z;

   // approximately reduce module pi/2 and pi/16
   Double< T > t;
   T q = std::floor( r[ 0 ] / Double< T >::_pi2()[ 0 ] + 0.5f );
   t = r - Double< T >::_pi2() * q;
   const int j = static_cast< int >( q );
   const int abs_j = std::abs( j );
   q = std::floor( t[ 0 ] / Double< T >::_pi16()[ 0 ] + 0.5f );
   t -= Double< T >::_pi16() * q;
   const int k = static_cast< int >( q );
   const int abs_k = std::abs( k );

   if( abs_j > 2 ) {
      Double< T >::error( "(Double<T>::sincos): Cannot reduce modulo pi/2." );
      cos_A = sin_A = Double< T >::_nan();
      return { sin_A, cos_A };
   }

   if( abs_k > 4 ) {
      Double< T >::error( "(Double<T>::sincos): Cannot reduce modulo pi/16." );
      cos_A = sin_A = Double< T >::_nan();
      return { sin_A, cos_A };
   }

   Double< T > sin_t;
   Double< T > cos_t;
   Double< T > s;
   Double< T > c;

   auto sct = sincos_taylor( t );
   sin_t = sct.first;
   cos_t = sct.second;

   if( abs_k == 0 ) {
      s = sin_t;
      c = cos_t;
   }
   else {
      Double< T > u( Double< T >::cos_table( abs_k - 1 )[ 0 ], Double< T >::cos_table( abs_k - 1 )[ 1 ] );
      Double< T > v( Double< T >::sin_table( abs_k - 1 )[ 0 ], Double< T >::sin_table( abs_k - 1 )[ 1 ] );

      if( k > 0 ) {
         s = u * sin_t + v * cos_t;
         c = u * cos_t - v * sin_t;
      }
      else {
         s = u * sin_t - v * cos_t;
         c = u * cos_t + v * sin_t;
      }
   }

   if( abs_j == 0 ) {
      sin_A = s;
      cos_A = c;
   }
   else if( j == 1 ) {
      sin_A = c;
      cos_A = -s;
   }
   else if( j == -1 ) {
      sin_A = -c;
      cos_A = s;
   }
   else {
      sin_A = -s;
      cos_A = -c;
   }
   return { sin_A, cos_A };
}
template< typename T >
__cuda_callable__
constexpr Double< T >
asin( const Double< T >& a )
{
   Double< T > abs_a = abs( a );

   if( abs_a > 1.0f ) {
      Double< T >::error( "(Double<T>::asin): Argument out of domain." );
      return Double< T >::_nan();
   }

   if( abs_a.is_one() ) {
      return ( a.is_positive() ) ? Double< T >::_pi2() : -Double< T >::_pi2();
   }

   return atan2( a, sqrt( 1.0f - sqr( a ) ) );
}

template< typename T >
__cuda_callable__
constexpr Double< T >
acos( const Double< T >& a )
{
   Double< T > abs_a = abs( a );

   if( abs_a > 1.0f ) {
      Double< T >::error( "(Double<T>::acos): Argument out of domain." );
      return Double< T >::_nan();
   }

   if( abs_a.is_one() ) {
      return ( a.is_positive() ) ? Double< T >( 0.0 ) : Double< T >::_pi();
   }

   return atan2( sqrt( 1.0f - sqr( a ) ), a );
}

template< typename T >
__cuda_callable__
constexpr Double< T >
atan2( const Double< T >& y, const Double< T >& x )
{
   /* Strategy: Instead of using Taylor series to compute
      arctan, we instead use Newton's iteration to solve
      the equation

         sin(z) = y/r    or    cos(z) = x/r

      where r = sqrt(x^2 + y^2).
      The iteration is given by

         z' = z + (y - sin(z)) / cos(z)          (for equation 1)
         z' = z - (x - cos(z)) / sin(z)          (for equation 2)

      Here, x and y are normalized so that x^2 + y^2 = 1.
      If |x| > |y|, then first iteration is used since the
      denominator is larger.  Otherwise, the second is used.
   */

   if( x.is_zero() ) {
      if( y.is_zero() ) {
         /* Both x and y is zero. */
         Double< T >::error( "(Double<T>::atan2): Both arguments zero." );
         return Double< T >::_nan();
      }

      return ( y.is_positive() ) ? Double< T >::_pi2() : -Double< T >::_pi2();
   }
   else if( y.is_zero() ) {
      return ( x.is_positive() ) ? Double< T >( 0.0 ) : Double< T >::_pi();
   }

   if( x == y ) {
      return ( y.is_positive() ) ? Double< T >::_pi4() : -Double< T >::_3pi4();
   }

   if( x == -y ) {
      return ( y.is_positive() ) ? Double< T >::_3pi4() : -Double< T >::_pi4();
   }

   Double< T > r = sqrt( sqr( x ) + sqr( y ) );
   Double< T > xx = x / r;
   Double< T > yy = y / r;

   /* Compute double precision approximation to atan. */
   Double< T > z = std::atan2( to_T( y ), to_T( x ) );
   Double< T > sin_z, cos_z;

   if( std::abs( xx[ 0 ] ) > std::abs( yy[ 0 ] ) ) {
      /* Use Newton iteration 1.  z' = z + (y - sin(z)) / cos(z)  */
      auto sc = sincos( z );
      sin_z = sc.first;
      cos_z = sc.second;
      z += ( yy - sin_z ) / cos_z;
   }
   else {
      /* Use Newton iteration 2.  z' = z - (x - cos(z)) / sin(z)  */
      auto sc = sincos( z );
      sin_z = sc.first;
      cos_z = sc.second;
      z -= ( xx - cos_z ) / sin_z;
   }

   return z;
}

template< typename T >
__cuda_callable__
Double< T >
atan( const Double< T >& a )
{
   return atan2( a, Double< T >( 1.0 ) );
}

template< typename T >
__cuda_callable__
constexpr Double< T >
sinh( const Double< T >& a )
{
   if( a.is_zero() ) {
      return 0.0f;
   }

   if( abs( a ) > 0.05f ) {
      Double< T > ea = exp( a );
      return mul_pwr2( ea - inv( ea ), static_cast<T>(0.5f) );
   }

   /* since a is small, using the above formula gives
      a lot of cancellation.  So use Taylor series.   */
   Double< T > s = a;
   Double< T > t = a;
   Double< T > r = sqr( t );
   double m = 1.0f;
   double thresh = std::abs( ( to_T( a ) ) * Double< T >::_eps() );

   do {
      m += 2.0f;
      t *= r;
      t /= ( m - 1 ) * m;

      s += t;
   } while( abs( t ) > thresh );

   return s;
}
template< typename T >
__cuda_callable__
constexpr Double< T >
cosh( const Double< T >& a )
{
   if( a.is_zero() ) {
      return 1.0f;
   }

   Double< T > ea = exp( a );
   return mul_pwr2( ea + inv( ea ), static_cast<T>(0.5f) );
}

template< typename T >
__cuda_callable__
constexpr Double< T >
tanh( const Double< T >& a )
{
   if( a.is_zero() ) {
      return 0.0f;
   }

   if( std::abs( to_T( a ) ) > 0.05f ) {
      Double< T > ea = exp( a );
      Double< T > inv_ea = inv( ea );
      return ( ea - inv_ea ) / ( ea + inv_ea );
   }
   else {
      Double< T > s, c;
      s = sinh( a );
      c = sqrt( 1.0f + sqr( s ) );
      return s / c;
   }
}

template< typename T >
__cuda_callable__
constexpr twoD< T >
sincosh( const Double< T >& a )
{
   Double< T > s, c;
   if( std::abs( to_T( a ) ) <= 0.05f ) {
      s = sinh( a );
      c = sqrt( 1.0f + sqr( s ) );
   }
   else {
      Double< T > ea = exp( a );
      Double< T > inv_ea = inv( ea );
      s = mul_pwr2( ea - inv_ea, static_cast<T>(0.5f));
      c = mul_pwr2( ea + inv_ea, static_cast<T>(0.5f) );
   }
   return { s, c };
}

template< typename T >
__cuda_callable__
constexpr Double< T >
asinh( const Double< T >& a )
{
   return log( a + sqrt( sqr( a ) + 1.0 ) );
}

template< typename T >
__cuda_callable__
constexpr Double< T >
acosh( const Double< T >& a )
{
   if( a < 1.0f ) {
      Double< T >::error( "(Double<T>::acosh): Argument out of domain." );
      return Double< T >::_nan();
   }

   return log( a + sqrt( sqr( a ) - 1.0f ) );
}

template< typename T >
__cuda_callable__
constexpr Double< T >
atanh( const Double< T >& a )
{
   if( abs( a ) >= 1.0f ) {
      Double< T >::error( "(Double<T>::atanh): Argument out of domain." );
      return Double< T >::_nan();
   }

   return mul_pwr2( log( ( 1.0f + a ) / ( 1.0f - a ) ), static_cast<T>(0.5f)  );
}

}  //namespace TNL::Arithmetics

#endif  //DOUBLEGONIO_H
