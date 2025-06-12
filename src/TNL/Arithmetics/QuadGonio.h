//
// Created by stloufra on 6/9/25.
//

#ifndef QUADGONIO_H
#define QUADGONIO_H
#include "Quad.h"
#pragma once
#define DEBUG_ARTH_ATAN2
namespace TNL::Arithmetics {
template< typename T >
struct twoQ
{
   Quad< T > first;
   Quad< T > second;
};

template< typename T >
__cuda_callable__
constexpr static Quad< T >
sin_taylor( const Quad< T >& a )
{
   const T thresh = static_cast<T>(0.5) * Quad<T>::_eps() * std::abs(to_T(a));
   Quad<T> p;
   Quad<T> s;
   Quad<T> t;
   Quad<T> x;

   if (a.is_zero()) {
      return 0.0f;
   }

   x = -sqr(a);
   s = a;
   p = a;
   int i = 0;
   do {
      p *= x;
      t = p * Quad<T>::_inv_factor(i);
      s += t;
      i += 2;
   } while (i < 15 && std::abs(to_T(t)) > thresh);

   return s;
}

template< typename T >
__cuda_callable__
constexpr static Quad< T >
cos_taylor( const Quad< T >& a )
{
   const T thresh = static_cast<T>(0.5) * Quad<T>::_eps() * std::abs(to_T(a));
   Quad<T> p;
   Quad<T> s;
   Quad<T> t;
   Quad<T> x;

   if (a.is_zero()) {
      return 1.0f;
   }
   x = -sqr(a);
   s = static_cast<T>(1.0) + mul_pwr2(x, static_cast<T>(0.5));
   p = x;
   int i = 1;
   do {
      p *= x;
      t = p *  Quad<T>::_inv_factor(i);
      s += t;
      i += 2;
   } while (i < 15 && std::abs(to_T(t)) > thresh);

   return s;
}
template< typename T >
__cuda_callable__
constexpr static twoQ< T >
sincos_taylor( const Quad< T >& a )
{
   Quad< T > sin_a;
   Quad< T > cos_a;
   if( a.is_zero() ) {
      sin_a = 0.0f;
      cos_a = 1.0f;
      return { sin_a, cos_a };
   }

   sin_a = sin_taylor( a );
   #ifdef DEBUG
   printf( "My sin_a = %e, its sqr %e, 1- sqr = %e\n", to_T( sin_a ), to_T( sqr( sin_a ) ), to_T( 1.0f - sqr( sin_a ) ) );
   #endif
   cos_a = sqrt(static_cast<T>(1.0f) - sqr( sin_a ) );
   #ifdef DEBUG
   printf( "Got here after sqrt().\n" );
   #endif

   return { sin_a, cos_a };
}

template< typename T >
__cuda_callable__
constexpr Quad< T >
sin( const Quad< T >& A )
{
   /* Strategy.  To compute sin(x), we choose integers a, b so that

        x = s + a * (pi/2) + b * (pi/1024)

      and |s| <= pi/2048.  Using a precomputed table of
      sin(k pi / 1024) and cos(k pi / 1024), we can compute
      sin(x) from sin(s) and cos(s).  This greatly increases the
      convergence of the sine Taylor series.                          */
   if( A.is_zero() ) {
      return 0.0f;
      #ifdef DEBUG_ARTH
      printf("sin is 0\n");
      #endif
   }

   // approximately reduce modulo 2*pi
   Quad< T > z = nint( A / Quad< T >::_2pi() );
   Quad< T > r = A - Quad< T >::_2pi() * z;

   // approximately reduce modulo pi/2 and then modulo pi/16.
   Quad< T > t;
   T q = std::floor( r[ 0 ] / Quad< T >::_pi2()[ 0 ] + 0.5f );
   t = r - Quad< T >::_pi2() * q;
   const int j = static_cast< int >( q );
   q = std::floor( t[ 0 ] / Quad< T >::_pi1024()[ 0 ] + 0.5f );
   t -= Quad< T >::_pi1024() * q;
   const int k = static_cast< int >( q );
   const int abs_k = std::abs( k );

   if( j < -2 || j > 2 ) {
      Quad< T >::error( "(Quad<T>::sin): Cannot reduce modulo pi/2." );
      return Quad< T >::_nan();
   }

   if( abs_k > 256 ) {
      Quad< T >::error( "(Quad<T>::sin): Cannot reduce modulo pi/1024." );
      return Quad< T >::_nan();
   }
   #ifdef DEBUG_ARTH
   printf("My T is: %.18e, %.18e, %.18e, %.18e",t[0], t[1], t[2], t[3] );
   #endif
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

   Quad< T > sin_t, cos_t;
   Quad< T > u = Quad< T >::_cos_table(abs_k-1);
   Quad< T > v = Quad< T >::_sin_table(abs_k-1);
   auto sct = sincos_taylor( t );
   sin_t = sct.first;
   cos_t = sct.second;

   if (j == 0) {
      if (k > 0) {
         r = u * sin_t + v * cos_t;
      } else {
         r = u * sin_t - v * cos_t;
      }
   } else if (j == 1) {
      if (k > 0) {
         r = u * cos_t - v * sin_t;
      } else {
         r = u * cos_t + v * sin_t;
      }
   } else if (j == -1) {
      if (k > 0) {
         r = v * sin_t - u * cos_t;
      } else {
         r = - u * cos_t - v * sin_t;
      }
   } else {
      if (k > 0) {
         r = - u * sin_t - v * cos_t;
      } else {
         r = v * cos_t - u * sin_t;
      }
   }

   return r;
}


template< typename T >
__cuda_callable__
constexpr Quad< T >
cos( const Quad< T >& A )
{
   /* Strategy.  To compute sin(x), we choose integers a, b so that

        x = s + a * (pi/2) + b * (pi/1024)

      and |s| <= pi/2048.  Using a precomputed table of
      sin(k pi / 1024) and cos(k pi / 1024), we can compute
      sin(x) from sin(s) and cos(s).  This greatly increases the
      convergence of the sine Taylor series.                          */
   if( A.is_zero() ) {
      return 1.0f;
      #ifdef DEBUG_ARTH
      printf("sin is 0\n");
      #endif
   }

   // approximately reduce modulo 2*pi
   Quad< T > z = nint( A / Quad< T >::_2pi() );
   Quad< T > r = A - Quad< T >::_2pi() * z;

   // approximately reduce modulo pi/2 and then modulo pi/16.
   Quad< T > t;
   T q = std::floor( r[ 0 ] / Quad< T >::_pi2()[ 0 ] + 0.5f );
   t = r - Quad< T >::_pi2() * q;
   const int j = static_cast< int >( q );
   q = std::floor( t[ 0 ] / Quad< T >::_pi1024()[ 0 ] + 0.5f );
   t -= Quad< T >::_pi1024() * q;
   const int k = static_cast< int >( q );
   const int abs_k = std::abs( k );

   if( j < -2 || j > 2 ) {
      Quad< T >::error( "(Quad<T>::cos): Cannot reduce modulo pi/2." );
      return Quad< T >::_nan();
   }

   if( abs_k > 256 ) {
      Quad< T >::error( "(Quad<T>::cos): Cannot reduce modulo pi/1024." );
      return Quad< T >::_nan();
   }
   #ifdef DEBUG_ARTH
   printf("My T is: %.18e, %.18e, %.18e, %.18e",t[0], t[1], t[2], t[3] );
   #endif

   if (k == 0) {
      switch (j) {
         case 0:
            return cos_taylor(t);
         case 1:
            return -sin_taylor(t);
         case -1:
            return sin_taylor(t);
         default:
            return -cos_taylor(t);
      }
   }


   Quad< T > sin_t, cos_t;
   Quad< T > u = Quad< T >::_cos_table(abs_k-1);
   Quad< T > v = Quad< T >::_sin_table(abs_k-1);
   auto sct = sincos_taylor( t );
   sin_t = sct.first;
   cos_t = sct.second;

   if (j == 0) {
      if (k > 0) {
         r = u * cos_t - v * sin_t;
      } else {
         r = u * cos_t + v * sin_t;
      }
   } else if (j == 1) {
      if (k > 0) {
         r = - u * sin_t - v * cos_t;
      } else {
         r = v * cos_t - u * sin_t;
      }
   } else if (j == -1) {
      if (k > 0) {
         r = u * sin_t + v * cos_t;
      } else {
         r = u * sin_t - v * cos_t;
      }
   } else {
      if (k > 0) {
         r = v * sin_t - u * cos_t;
      } else {
         r = - u * cos_t - v * sin_t;
      }
   }


   return r;
}
template< typename T >
__cuda_callable__
constexpr twoQ< T >
sincos( const Quad< T >& A )
{
   Quad< T > sin_a;
   Quad< T > cos_a;

   // approximately reduce modulo 2*pi
   Quad< T > z = nint( A / Quad< T >::_2pi() );
   Quad< T > r = A - Quad< T >::_2pi() * z;

   // approximately reduce modulo pi/2 and then modulo pi/16.
   Quad< T > t;
   T q = std::floor( r[ 0 ] / Quad< T >::_pi2()[ 0 ] + 0.5f );
   t = r - Quad< T >::_pi2() * q;
   const int j = static_cast< int >( q );
   q = std::floor( t[ 0 ] / Quad< T >::_pi1024()[ 0 ] + 0.5f );
   t -= Quad< T >::_pi1024() * q;
   const int k = static_cast< int >( q );
   const int abs_k = std::abs( k );

  if( j < -2 || j > 2 ) {
      Quad< T >::error( "(Quad<T>::sincos): Cannot reduce modulo pi/2." );
      return {Quad< T >::_nan(), Quad< T >::_nan()};
   }

   if( abs_k > 256 ) {
      Quad< T >::error( "(Quad<T>::sincos): Cannot reduce modulo pi/1024." );
      return {Quad< T >::_nan(), Quad< T >::_nan()};
   }

   Quad<T> sin_t, cos_t;
   auto sct = sincos_taylor( t );
   sin_t = sct.first;
   cos_t = sct.second;

   if (k == 0) {
    if (j == 0) {
      sin_a = sin_t;
      cos_a = cos_t;
    } else if (j == 1) {
      sin_a = cos_t;
      cos_a = -sin_t;
    } else if (j == -1) {
      sin_a = -cos_t;
      cos_a = sin_t;
    } else {
      sin_a = -sin_t;
      cos_a = -cos_t;
    }
    return{sin_a, cos_a};
  }

   Quad< T > u = Quad< T >::_cos_table(abs_k-1);
   Quad< T > v = Quad< T >::_sin_table(abs_k-1);

   if (j == 0) {
    if (k > 0) {
      sin_a = u * sin_t + v * cos_t;
      cos_a = u * cos_t - v * sin_t;
    } else {
      sin_a = u * sin_t - v * cos_t;
      cos_a = u * cos_t + v * sin_t;
    }
  } else if (j == 1) {
    if (k > 0) {
      cos_a = - u * sin_t - v * cos_t;
      sin_a = u * cos_t - v * sin_t;
    } else {
      cos_a = v * cos_t - u * sin_t;
      sin_a = u * cos_t + v * sin_t;
    }
  } else if (j == -1) {
    if (k > 0) {
      cos_a = u * sin_t + v * cos_t;
      sin_a =  v * sin_t - u * cos_t;
    } else {
      cos_a = u * sin_t - v * cos_t;
      sin_a = - u * cos_t - v * sin_t;
    }
  } else {
    if (k > 0) {
      sin_a = - u * sin_t - v * cos_t;
      cos_a = v * sin_t - u * cos_t;
    } else {
      sin_a = v * cos_t - u * sin_t;
      cos_a = - u * cos_t - v * sin_t;
    }
  }
   return { sin_a, cos_a };
}

template< typename T >
__cuda_callable__
constexpr Quad< T >
tan( const Quad< T >& A )
{
   Quad< T > s;
   Quad< T > c;
   auto sc = sincos( A );
   return sc.first / sc.second;
}

template< typename T >
__cuda_callable__
constexpr Quad< T >
atan2( const Quad< T >& y, const Quad<T>& x )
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

   if (x.is_zero()) {

      if (y.is_zero()) {
         /* Both x and y is zero. */
         Quad<T>::error("(Quad<T>::atan2): Both arguments zero.");
         return Quad<T>::_nan();
      }

      return (y.is_positive()) ? Quad<T>::_pi2() : -Quad<T>::_pi2();
   } else if (y.is_zero()) {
      return (x.is_positive()) ? Quad<T>(static_cast<T>(0.0)) : Quad<T>::_pi();
   }

   if (x == y) {
      return (y.is_positive()) ? Quad<T>::_pi4() : -Quad<T>::_3pi4();
   }

   if (x == -y) {
      return (y.is_positive()) ? Quad<T>::_3pi4() : -Quad<T>::_pi4();
   }

   Quad<T> r = sqrt(sqr(x) + sqr(y));
   Quad<T> xx = x / r;
   Quad<T> yy = y / r;

   /* Compute double precision approximation to atan. */
   Quad<T> z = std::atan2(to_T(y), to_T(x));
   Quad<T> sin_z;
   Quad<T> cos_z;

   #ifdef DEBUG_ARTH_ATAN2
   printf("Atan2 got here.\n");
   #endif

   if (std::abs(xx[0]) > std::abs(yy[0])) {
      /* Use Newton iteration 1.  z' = z + (y - sin(z)) / cos(z)  */
      const auto sc1 = sincos(z);
      z += (yy - sc1.first) / sc1.second;
      const auto sc2 = sincos(z);
      z += (yy - sc2.first) / sc2.second;
      const auto sc3 = sincos(z);
      z += (yy - sc3.first) / sc3.second;
   } else {
      /* Use Newton iteration 2.  z' = z - (x - cos(z)) / sin(z)  */
      const auto sc1 = sincos(z);
      z -= (xx - sc1.second) / sc1.first;
      const auto sc2 = sincos(z);
      z -= (xx - sc2.second) / sc2.first;
      const auto sc3 = sincos(z);
      z -= (xx - sc3.second) / sc3.first;
   }

   return z;
}

template< typename T >
__cuda_callable__
constexpr Quad< T >
asin( const Quad< T >& a ) {
   Quad<T> abs_a = abs(a);

   if (abs_a > static_cast<T>(1.0)) {
      Quad<T>::error("(Quad<T>::asin): Argument out of domain.");
      return Quad<T>::_nan();
   }

   if (abs_a.is_one()) {
      return (a.is_positive()) ? Quad<T>::_pi2() : -Quad<T>::_pi2();
   }

   return atan2(a, sqrt(static_cast<T>(1.0) - sqr(a)));
}

template< typename T >
__cuda_callable__
constexpr Quad< T >
acos( const Quad< T >& a ) {
   Quad<T> abs_a = abs(a);

   if (abs_a > static_cast<T>(1.0)) {
      Quad<T>::error("(Quad<T>::acos): Argument out of domain.");
      return Quad<T>::_nan();
   }

   if (abs_a.is_one()) {
      return (a.is_positive()) ? Quad<T>(0.0) : Quad<T>::_pi();
   }

   return atan2(sqrt(static_cast<T>(1.0) - sqr(a)), a);
}

template< typename T >
__cuda_callable__
Quad< T >
atan( const Quad< T >& a ) {
   return atan2(a, Quad<T>(static_cast<T>(1.0)));
}


template< typename T >
__cuda_callable__
constexpr Quad< T >
sinh( const Quad< T >& a )
{
 if (a.is_zero()) {
    return static_cast<T>(0.0);
  }

  if (abs(a) > static_cast<T>(0.05)) {
    Quad<T> ea = exp(a);
    return mul_pwr2(ea - inv(ea), static_cast<T>(0.5));
  }

  /* Since a is small, using the above formula gives
     a lot of cancellation.   So use Taylor series. */
  Quad<T> s = a;
  Quad<T> t = a;
  Quad<T> r = sqr(t);
  T m = static_cast<T>(1.0);
  T thresh = std::abs(to_T(a) * Quad<T>::_eps());

  do {
    m += static_cast<T>(2.0);
    t *= r;
    t /= (m-1) * m;

    s += t;
  } while (abs(t) > thresh);

  return s;
}

template< typename T >
__cuda_callable__
constexpr Quad< T >
cosh( const Quad< T >& a )
{
if (a.is_zero()) {
    return 1.0;
  }

  Quad<T> ea = exp(a);
  return mul_pwr2(ea + inv(ea), 0.5);
}

template< typename T >
__cuda_callable__
constexpr Quad< T >
tanh( const Quad< T >& a ) {
  if (a.is_zero()) {
    return static_cast<T>(0.0);
  }

  if (std::abs(to_T(a)) > static_cast<T>(0.05)) {
    Quad<T> ea = exp(a);
    Quad<T> inv_ea = inv(ea);
    return (ea - inv_ea) / (ea + inv_ea);
  } else {
    Quad<T> s, c;
    s = sinh(a);
    c = sqrt(static_cast<T>(1.0) + sqr(s));
    return s / c;
  }
}

template< typename T >
__cuda_callable__
constexpr Quad< T >
asinh( const Quad< T >& a ){

  return log(a + sqrt(sqr(a) + static_cast<T>(1.0)));
}

template< typename T >
__cuda_callable__
constexpr Quad< T >
acosh( const Quad< T >& a ){
  if (a < static_cast<T>(1.0)) {
    Quad<T>::error("(Quad<T>::acosh): Argument out of domain.");
    return Quad<T>::_nan();
  }

  return log(a + sqrt(sqr(a) - static_cast<T>( 1.0)));
}

template< typename T >
__cuda_callable__
constexpr Quad< T >
atanh( const Quad< T >& a ){
  if (abs(a) >= static_cast<T>(1.0)) {
    Quad<T>::error("(Quad<T>::atanh): Argument out of domain.");
    return Quad<T>::_nan();
  }

  return mul_pwr2(log((static_cast<T>(1.0) + a) / (static_cast<T>(1.0) - a)), static_cast<T>(0.5));
}
}
#endif  //QUADGONIO_H
