// SPDX-FileComment: This file is part of TNL - Template Numerical Library (https://tnl-project.org/)
// SPDX-License-Identifier: MIT

/***
 * Authors:
 * Oberhuber Tomas, tomas.oberhuber@fjfi.cvut.cz
 * Stloukal Frantisek, fstlouka@cern.ch
 */

#ifndef TNL_Arithmetics_QUAD_H
#define TNL_Arithmetics_QUAD_H

#pragma once

#include <cmath>
#include <cstdio>
#include <iostream>
#include <string>
#include <TNL/Backend/Macros.h>
#include <TNL/Math.h>
#include <TNL/MPI/getDataType.h>
#include <TNL/Arithmetics/errorFreeOPs.h>
#include <limits>
#include "Double.h"

#ifdef isnan
   #undef isnan
#endif

#ifdef isfinite
   #undef isfinite
#endif

#ifdef isinf
   #undef isinf
#endif

#ifdef max
   #undef max
#endif

#ifdef min
   #undef min
#endif

namespace TNL::Arithmetics {

template< typename T >
class alignas( 4 * sizeof( T ) ) Quad
{
   static_assert( std::is_same_v< T, float > || std::is_same_v< T, double >,
                  "Quad<T> can only be instantiated with float or double." );

private:
   T data[ 4 ];

   __host__
   __device__
   static constexpr T
   getNaN();
   __host__
   __device__
   static constexpr T
   getInf();


   public:
   using BaseType = T;

   //-----DEFINED IN QUADCONSTANTS.HPP-----

   __host__
   __device__
   static constexpr Quad< T >
   _e();
   __host__
   __device__
   static constexpr Quad< T >
   _log2();
   __host__
   __device__
   static constexpr Quad< T >
   _log10();

   __host__
   __device__
   static constexpr Quad< T >
   _nan();
   __host__
   __device__
   static constexpr Quad< T >
   _inf();

   __host__
   __device__
   static constexpr Quad< T >
   _2pi();
   __host__
   __device__
   static constexpr Quad< T >
   _pi();
   __host__
   __device__
   static constexpr Quad< T >
   _pi1024();
   __host__
   __device__
   static constexpr Quad< T >
   _pi2();
   __host__
   __device__
   static constexpr Quad< T >
   _pi4();
   __host__
   __device__
   static constexpr Quad< T >
   _3pi4();
   __host__
   __device__
   static constexpr Quad< T >
   _sin_table( int idx );
   __host__
   __device__
   static constexpr Quad< T >
   _cos_table( int idx );

   __host__
   __device__
   static constexpr T
   _eps();

   __host__
   __device__
   static constexpr Quad< T >
   _inv_factor( int idx );

   //----------ASSIGN AND COPY----------------

   __cuda_callable__
   constexpr Quad() = default;

   __cuda_callable__
   constexpr Quad( T, T, T, T );
   __cuda_callable__
   constexpr Quad( const int& );

   template< typename U, std::enable_if_t< std::is_same_v< U, float >, int > = 0 >
   __cuda_callable__
   constexpr Quad( const U rhs );

   template< typename U, std::enable_if_t< std::is_same_v< U, double >, int > = 0 >
   __cuda_callable__
   constexpr Quad( const U rhs );

   explicit __cuda_callable__
   constexpr Quad(const Double<T>& Rhs);

   __cuda_callable__
   constexpr Quad( const Quad& other ) = default;
   __cuda_callable__
   constexpr Quad( Quad&& other ) noexcept = default;

   template< typename U >
   __cuda_callable__
   constexpr Quad( const Quad< U >& other );

   __cuda_callable__
   constexpr Quad&
   operator=( const Quad& other ) = default;
   __cuda_callable__
   constexpr Quad&
   operator=( Quad&& other ) noexcept = default;
   template< typename U >
   __cuda_callable__
   constexpr Quad&
   operator=( const Quad< U >& Other );

   __cuda_callable__
   explicit constexpr
   operator T() const;

   __cuda_callable__
   constexpr T&
   operator[]( int idx );

   __cuda_callable__
   constexpr const T&
   operator[]( int idx ) const;

   //--------------SELF ADDS AND SUBS-------------
   __cuda_callable__
   constexpr __tnl_inline__ static Quad< T >
   ieee_add( const Quad< T >& a, const Quad< T >& b );

   __cuda_callable__
   constexpr __tnl_inline__ static Quad< T >
   sloppy_add( const Quad< T >& a, const Quad< T >& b );

   template< typename U >
   __cuda_callable__
   constexpr Quad< T >&
   operator+=( const U& a );

   __cuda_callable__
   constexpr Quad< T >&
   operator+=( const Double<T>& A );

   __cuda_callable__
   constexpr Quad< T >&
   operator+=( const Quad< T >& A );

   template< typename U >
   __cuda_callable__
   constexpr Quad< T >&
   operator-=( const U& a );

   __cuda_callable__
   constexpr Quad< T >&
   operator-=( const Quad< T >& A );

   __cuda_callable__
   constexpr Quad< T >&
   operator-=( const Double< T >& A );

   //UNARY MINUS
   __cuda_callable__
   constexpr Quad< T >
   operator-() const;
   //-----------SELF MULT AND DIVS-------------

   template< typename U >
   __cuda_callable__
   constexpr Quad< T >&
   operator*=( const U& a );

   __cuda_callable__
   constexpr Quad< T >&
   operator*=( const Double< T >& A );

   __cuda_callable__
   constexpr Quad< T >&
   operator*=( const Quad< T >& A );

   __cuda_callable__
   constexpr __tnl_inline__ static Quad<T> sloppy_mul( const Quad< T >& A, const Quad< T >& B );

   __cuda_callable__
   constexpr __tnl_inline__ static Quad<T> ieee_mul( const Quad< T >& A, const Quad< T >& B );

   template< typename U >
   __cuda_callable__
   constexpr Quad< T >&
   operator/=( const U& a );

   __cuda_callable__
   constexpr Quad< T >&
   operator/=( const Quad< T >& A );

   __cuda_callable__
   constexpr Quad< T >&
   operator/=( const Double< T >& A );

   __cuda_callable__
   constexpr __tnl_inline__ static Quad<T> sloppy_div( const Quad< T >& A, const Quad< T >& B );

   __cuda_callable__
   constexpr __tnl_inline__ static Quad<T> ieee_div( const Quad< T >& A, const Quad< T >& B );

   __cuda_callable__
   constexpr __tnl_inline__ static Quad<T> sloppy_div( const Quad< T >& A, const Double< T >& B );

   __cuda_callable__
   constexpr __tnl_inline__ static Quad<T> ieee_div_D( const Quad< T >& A, const Double< T >& B );

   //check functions

   __cuda_callable__
   [[nodiscard]] constexpr __tnl_inline__ bool
   is_inf() const;

   // ------------- HELP FUNCTIONS -----------


   __cuda_callable__
   void
   prettyPrint()
   {
      if constexpr( std::is_same_v< T, double > ) {
         printf( "[0]: %.16e, [1]: %.16e, [2]: %.16e, [3]: %.16e \n", data[ 0 ], data[ 1 ], data[ 2 ], data[ 3 ] );
      }
      if constexpr( std::is_same_v< T, float > ) {
         printf( "[0]: %.7e, [1]: %.7e, [2]: %.7e, [3]: %.7e \n", data[ 0 ], data[ 1 ], data[ 2 ], data[ 3 ] );
      }
   }
};

// --------------- ADITION --------------
template< typename T, typename U, std::enable_if_t< std::is_arithmetic_v< U > || std::is_same_v< U, Quad< T > >, int > = 0 >
__cuda_callable__
constexpr Quad< T >
operator+( const Quad< T >& A, const U& b );

template< typename T, typename U, std::enable_if_t< std::is_arithmetic_v< U > || std::is_same_v< U, Quad< T > >, int > = 0 >
__cuda_callable__
constexpr Quad< T >
operator+( const U& b, const Quad< T >& A );

template< typename T >
__cuda_callable__
constexpr Quad< T >
operator+( const Quad< T >& A, const Double< T >& B );

template< typename T >
__cuda_callable__
constexpr Quad< T >
operator+( const Double< T >& A, const Quad< T >& B );

template< typename T >
__cuda_callable__
constexpr Quad< T >
operator+( const Quad< T >& A, const Quad< T >& B );

// --------------- SUBTRACTION --------------
template< typename T, typename U, std::enable_if_t< std::is_arithmetic_v< U > || std::is_same_v< U, Quad< T > >, int > = 0 >
__cuda_callable__
constexpr Quad< T >
operator-( const Quad< T >& A, const U& b );

template< typename T, typename U, std::enable_if_t< std::is_arithmetic_v< U > || std::is_same_v< U, Quad< T > >, int > = 0 >
__cuda_callable__
constexpr Quad< T >
operator-( const U& b, const Quad< T >& A );

template<typename T>
__cuda_callable__
constexpr Quad< T >
operator-( const Quad< T >& A, const Double< T >& B );

template< typename T >
__cuda_callable__
constexpr Quad< T >
operator-( const Double< T >& A, const Quad< T >& B );

template< typename T >
__cuda_callable__
constexpr Quad< T >
operator-( const Quad< T >& A, const Quad< T >& B );

// ------------- MULTIPLICATION ------------
template< typename T >
__cuda_callable__
constexpr Quad< T >
mul_pwr2( const Quad< T >& a, T b );

template< typename T, typename U, std::enable_if_t< std::is_arithmetic_v< U > || std::is_same_v< U, Quad< T > >, int > = 0 >
__cuda_callable__
constexpr Quad< T >
operator*( const Quad< T >& A, const U& b );

template< typename T, typename U, std::enable_if_t< std::is_arithmetic_v< U > || std::is_same_v< U, Quad< T > >, int > = 0 >
__cuda_callable__
constexpr Quad< T >
operator*( const U& b, const Quad< T >& A );

template< typename T >
__cuda_callable__
constexpr Quad< T >
operator*( const Quad< T >& A, const Quad< T >& B );

// ------------- DIVISION ---------------

template< typename T, typename U, std::enable_if_t< std::is_arithmetic_v< U > || std::is_same_v< U, Quad< T > >, int > = 0 >
__cuda_callable__
constexpr Quad< T >
operator/( const Quad< T >& A, const U& b );

template< typename T, typename U, std::enable_if_t< std::is_arithmetic_v< U > || std::is_same_v< U, Quad< T > >, int > = 0 >
__cuda_callable__
constexpr Quad< T >
operator/( const U& b, const Quad< T >& A );

template< typename T >
__cuda_callable__
constexpr Quad< T >
operator/( const Quad< T >& A, const Double< T >& B );

template< typename T >
__cuda_callable__
constexpr Quad< T >
operator/( const Double< T >& A, const Quad< T >& B );

template< typename T >
__cuda_callable__
constexpr Quad< T >
operator/( const Quad< T >& A, const Quad< T >& B );

//------------- COMPARISON OPERATORS--------
// Equality operators
template< typename T, typename U, std::enable_if_t< std::is_arithmetic_v< U > || std::is_same_v< U, Quad< T > >, int > = 0 >
__cuda_callable__
constexpr bool operator==( const Quad< T >& A, const U& b );

template< typename T, typename U, std::enable_if_t< std::is_arithmetic_v< U > || std::is_same_v< U, Quad< T > >, int > = 0 >
__cuda_callable__
constexpr bool operator==( const U& a, const Quad< T >& B );

template< typename T >
__cuda_callable__
constexpr bool operator==( const Quad< T >& A, const Double< T >& B );

template< typename T >
__cuda_callable__
constexpr bool operator==( const Double< T >& A, const Quad< T >& B );

template< typename T >
__cuda_callable__
constexpr bool operator==( const Quad< T >& A, const Quad< T >& B );

// Inequality operators
template< typename T, typename U, std::enable_if_t< std::is_arithmetic_v< U > || std::is_same_v< U, Quad< T > >, int > = 0 >
__cuda_callable__
constexpr bool operator!=( const Quad< T >& A, const U& b );

template< typename T, typename U, std::enable_if_t< std::is_arithmetic_v< U > || std::is_same_v< U, Quad< T > >, int > = 0 >
__cuda_callable__
constexpr bool operator!=( const U& a, const Quad< T >& B );

template< typename T >
__cuda_callable__
constexpr bool operator!=( const Quad< T >& A, const Double< T >& B );

template< typename T >
__cuda_callable__
constexpr bool operator!=( const Double< T >& A, const Quad< T >& B );

template< typename T >
__cuda_callable__
constexpr bool operator!=( const Quad< T >& A, const Quad< T >& B );

// Less than operators
template< typename T, typename U, std::enable_if_t< std::is_arithmetic_v< U > || std::is_same_v< U, Quad< T > >, int > = 0 >
__cuda_callable__
constexpr bool operator<( const Quad< T >& A, const U& b );

template< typename T, typename U, std::enable_if_t< std::is_arithmetic_v< U > || std::is_same_v< U, Quad< T > >, int > = 0 >
__cuda_callable__
constexpr bool operator<( const U& a, const Quad< T >& B );

template< typename T >
__cuda_callable__
constexpr bool operator<( const Quad< T >& A, const Double< T >& B );

template< typename T >
__cuda_callable__
constexpr bool operator<( const Double< T >& A, const Quad< T >& B );

template< typename T >
__cuda_callable__
constexpr bool operator<( const Quad< T >& A, const Quad< T >& B );

// Greater than operators
template< typename T, typename U, std::enable_if_t< std::is_arithmetic_v< U > || std::is_same_v< U, Quad< T > >, int > = 0 >
__cuda_callable__
constexpr bool operator>( const Quad< T >& A, const U& b );

template< typename T, typename U, std::enable_if_t< std::is_arithmetic_v< U > || std::is_same_v< U, Quad< T > >, int > = 0 >
__cuda_callable__
constexpr bool operator>( const U& a, const Quad< T >& B );

template< typename T >
__cuda_callable__
constexpr bool operator>( const Quad< T >& A, const Double< T >& B );

template< typename T >
__cuda_callable__
constexpr bool operator>( const Double< T >& A, const Quad< T >& B );

template< typename T >
__cuda_callable__
constexpr bool operator>( const Quad< T >& A, const Quad< T >& B );

// Less than or equal operators
template< typename T, typename U, std::enable_if_t< std::is_arithmetic_v< U > || std::is_same_v< U, Quad< T > >, int > = 0 >
__cuda_callable__
constexpr bool operator<=( const Quad< T >& A, const U& b );

template< typename T, typename U, std::enable_if_t< std::is_arithmetic_v< U > || std::is_same_v< U, Quad< T > >, int > = 0 >
__cuda_callable__
constexpr bool operator<=( const U& a, const Quad< T >& B );

template< typename T >
__cuda_callable__
constexpr bool operator<=( const Quad< T >& A, const Double< T >& B );

template< typename T >
__cuda_callable__
constexpr bool operator<=( const Double< T >& A, const Quad< T >& B );

template< typename T >
__cuda_callable__
constexpr bool operator<=( const Quad< T >& A, const Quad< T >& B );

// Greater than or equal operators
template< typename T, typename U, std::enable_if_t< std::is_arithmetic_v< U > || std::is_same_v< U, Quad< T > >, int > = 0 >
__cuda_callable__
constexpr bool operator>=( const Quad< T >& A, const U& b );

template< typename T, typename U, std::enable_if_t< std::is_arithmetic_v< U > || std::is_same_v< U, Quad< T > >, int > = 0 >
__cuda_callable__
constexpr bool operator>=( const U& a, const Quad< T >& B );

template< typename T >
__cuda_callable__
constexpr bool operator>=( const Quad< T >& A, const Double< T >& B );

template< typename T >
__cuda_callable__
constexpr bool operator>=( const Double< T >& A, const Quad< T >& B );

template< typename T >
__cuda_callable__
constexpr bool operator>=( const Quad< T >& A, const Quad< T >& B );


// --------------- MIN/MAX ----------------------
// Quad - U
template< typename T, typename U, std::enable_if_t< std::is_arithmetic_v< U > || std::is_same_v< U, Quad< T > >, int > = 0 >
__cuda_callable__
constexpr Quad< T > min( const Quad< T >& a, const U& b );

template< typename T, typename U, std::enable_if_t< std::is_arithmetic_v< U > || std::is_same_v< U, Quad< T > >, int > = 0 >
__cuda_callable__
constexpr Quad< T > min( const U& a, const Quad< T >& b );

template< typename T, typename U, std::enable_if_t< std::is_arithmetic_v< U > || std::is_same_v< U, Quad< T > >, int > = 0 >
__cuda_callable__
constexpr Quad< T > max( const Quad< T >& a, const U& b );

template< typename T, typename U, std::enable_if_t< std::is_arithmetic_v< U > || std::is_same_v< U, Quad< T > >, int > = 0 >
__cuda_callable__
constexpr Quad< T > max( const U& a, const Quad< T >& b );

// Quad - Double
template< typename T >
__cuda_callable__
constexpr Quad< T > min( const Quad< T >& a, const Double< T >& b );

template< typename T >
__cuda_callable__
constexpr Quad< T > min( const Double< T >& a, const Quad< T >& b );

template< typename T >
__cuda_callable__
constexpr Quad< T > max( const Quad< T >& a, const Double< T >& b );

template< typename T >
__cuda_callable__
constexpr Quad< T > max( const Double< T >& a, const Quad< T >& b );
//Quad - Quad
template< typename T >
__cuda_callable__
constexpr Quad< T >
min( const Quad< T >& a, const Quad< T >& b );

template< typename T >
__cuda_callable__
constexpr Quad< T >
max( const Quad< T >& a, const Quad< T >& b );
// Three-way Quad min/max declarations
template< typename T >
__cuda_callable__
constexpr Quad< T > min( const Quad< T >& a, const Quad< T >& b, const Quad< T >& c );

template< typename T >
__cuda_callable__
constexpr Quad< T > max( const Quad< T >& a, const Quad< T >& b, const Quad< T >& c );

//-----------------TRANSCENDENTAL-------------------

//SQR AND POWER

template< typename T >
__cuda_callable__
constexpr Quad< T >
sqr( const Quad< T >& A );


template< typename T >
__cuda_callable__
constexpr Quad< T >
pow( const Quad< T >& A, int n );

template< typename T >
__cuda_callable__
constexpr Quad< T >
npwr( const Quad< T >& A, int n );
/*
template< typename T >
__cuda_callable__
constexpr Quad< T >
exp( const Quad< T >& A );


template< typename T >
__cuda_callable__
constexpr Quad< T >
ldexp( const Quad< T >& A, int n );

template< typename T >
__cuda_callable__
constexpr Quad< T >
log( const Quad< T >& A );
*/

/*
template< typename T, typename U, std::enable_if_t< std::is_arithmetic_v< U > || std::is_same_v< U, Quad< T > >, int > = 0 >
__cuda_callable__
constexpr Quad< T >
sqr( const U& a );
//TODO look if this does not colide with else in TNL
template< typename T >
__cuda_callable__
constexpr Quad< T >
pow( const Quad< T >& A, const Quad< T >& B );

template< typename T >
__cuda_callable__
constexpr Quad< T >
pow( const Quad< T >& A, int n );*/

}  //namespace TNL::Arithmetics

#include "Quad.hpp"
#include "QuadConst.hpp"

#endif
