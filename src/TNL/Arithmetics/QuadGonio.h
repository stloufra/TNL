//
// Created by stloufra on 6/9/25.
//

#ifndef QUADGONIO_H
#define QUADGONIO_H
#include "Quad.h"
#pragma once
//#define DEBUG_ARTH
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
}
#endif  //QUADGONIO_H
