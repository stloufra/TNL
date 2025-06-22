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
#include "unistd.h"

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
template<typename T>
class Double;  // Forward declaration

template< typename T >
struct twoQ;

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
   constexpr Quad( const Double< T >& Rhs );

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
   operator float() const;

   __cuda_callable__
   explicit constexpr
   operator double() const;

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
   operator+=( const Double< T >& A );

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

#define SELF_ASSIGN_OP_Q_F_Q_Q(OP_NAME, OP) \
   template<typename U> \
   __cuda_callable__ \
   constexpr Quad<T>& \
   OP_NAME(const Quad<U>& other);\

   SELF_ASSIGN_OP_Q_F_Q_Q(operator+=, +=)
   SELF_ASSIGN_OP_Q_F_Q_Q(operator-=, -=)
   SELF_ASSIGN_OP_Q_F_Q_Q(operator*=, *=)
   SELF_ASSIGN_OP_Q_F_Q_Q(operator/=, /=)
#undef SELF_ASSIGN_OP_D_F_D_D

   //UNARY PLUS
   __cuda_callable__
   constexpr Quad< T >
   operator+() const;

   //UNARY MINUS
   __cuda_callable__
   constexpr Quad< T >
   operator-() const;

   //INCREMENT/DECREMENT OPERATORS
   __cuda_callable__
   constexpr Quad< T >&
   operator++();

   __cuda_callable__
   constexpr Quad< T >&
   operator++(int);

    __cuda_callable__
   constexpr Quad< T >&
   operator--();

   __cuda_callable__
   constexpr Quad< T >&
   operator--(int);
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
   constexpr __tnl_inline__ static Quad< T >
   sloppy_mul( const Quad< T >& A, const Quad< T >& B );

   __cuda_callable__
   constexpr __tnl_inline__ static Quad< T >
   ieee_mul( const Quad< T >& A, const Quad< T >& B );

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
   constexpr __tnl_inline__ static Quad< T >
   sloppy_div( const Quad< T >& A, const Quad< T >& B );

   __cuda_callable__
   constexpr __tnl_inline__ static Quad< T >
   ieee_div( const Quad< T >& A, const Quad< T >& B );

   __cuda_callable__
   constexpr __tnl_inline__ static Quad< T >
   sloppy_div( const Quad< T >& A, const Double< T >& B );

   __cuda_callable__
   constexpr __tnl_inline__ static Quad< T >
   ieee_div_D( const Quad< T >& A, const Double< T >& B );

   //--------------HELP FUNCTIONS-----------
   __cuda_callable__
   [[nodiscard]] constexpr bool
   is_zero() const;

   __cuda_callable__
   [[nodiscard]] constexpr bool
   is_one() const;

   __cuda_callable__
   [[nodiscard]] constexpr bool
   is_positive() const;

   __cuda_callable__
   [[nodiscard]] constexpr bool
   is_negative() const;

   __cuda_callable__
   [[nodiscard]] constexpr bool
   is_inf() const;

   __cuda_callable__
   [[nodiscard]] constexpr bool
   is_nan() const;

   __host__
   __device__
   static void
   error( const char* msg );

   __host__
   [[nodiscard]] std::string
   to_string( int precision = get_default_precision(),
              int width = 0,
              std::ios_base::fmtflags fmt = std::ios_base::fmtflags( 0 ),
              bool showpos = false,
              bool uppercase = false,
              char fill = ' ' ) const;

   __host__
   __device__
   [[nodiscard]] char*
   to_cstr( int precision = get_default_precision(), bool uppercase = false, bool showpos = false ) const;

   __cuda_callable__
   void
   to_digits( char* s, int& expn, int precision ) const;

     __cuda_callable__
   static constexpr int
   get_default_precision();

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

   __cuda_callable__
   constexpr
   operator bool() const
   {
      return ! is_zero();
   }
};  //------------------------END OF DEFINITION Quad<T>---------------------

template< typename T >
__cuda_callable__
constexpr Quad< T >
abs( const Quad< T >& A );

template< typename T >
__cuda_callable__
constexpr Quad< T >
inv( const Quad< T >& A );

template< typename T >
__cuda_callable__
constexpr Quad< T >
floorQ( const Quad< T >& A );

template< typename T >
__cuda_callable__
constexpr Quad< T >
ceilQ( const Quad< T >& A );

template< typename T >
__cuda_callable__
constexpr int
floor( const Quad< T >& A );

template< typename T >
__cuda_callable__
constexpr int
ceil( const Quad< T >& A );

// --------------- ADITION --------------
template< typename T, typename U, std::enable_if_t< std::is_arithmetic_v< U >, int > = 0 >
__cuda_callable__
constexpr Quad< T >
operator+( const Quad< T >& A, const U& b );

template< typename T, typename U, std::enable_if_t< std::is_arithmetic_v< U >, int > = 0 >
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
template< typename T, typename U, std::enable_if_t< std::is_arithmetic_v< U >, int > = 0 >
__cuda_callable__
constexpr Quad< T >
operator-( const Quad< T >& A, const U& b );

template< typename T, typename U, std::enable_if_t< std::is_arithmetic_v< U >, int > = 0 >
__cuda_callable__
constexpr Quad< T >
operator-( const U& b, const Quad< T >& A );

template< typename T >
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

template< typename T, typename U, std::enable_if_t< std::is_arithmetic_v< U >, int > = 0 >
__cuda_callable__
constexpr Quad< T >
operator*( const Quad< T >& A, const U& b );

template< typename T, typename U, std::enable_if_t< std::is_arithmetic_v< U >, int > = 0 >
__cuda_callable__
constexpr Quad< T >
operator*( const U& b, const Quad< T >& A );

template< typename T >
__cuda_callable__
constexpr Quad< T >
operator*( const Quad< T >& A, const Quad< T >& B );

// ------------- DIVISION ---------------

template< typename T, typename U, std::enable_if_t< std::is_arithmetic_v< U >, int > = 0 >
__cuda_callable__
constexpr Quad< T >
operator/( const Quad< T >& A, const U& b );

template< typename T, typename U, std::enable_if_t< std::is_arithmetic_v< U >, int > = 0 >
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
//EQUALITY

template< typename T, typename U, std::enable_if_t< std::is_arithmetic_v< U >, int > = 0 >
__cuda_callable__
constexpr bool
operator==( const Quad< T >& A, const U& b );

template< typename T, typename U, std::enable_if_t< std::is_arithmetic_v< U >, int > = 0 >
__cuda_callable__
constexpr bool
operator==( const U& a, const Quad< T >& B );

template< typename T >
__cuda_callable__
constexpr bool
operator==( const Quad< T >& A, const Double< T >& B );

template< typename T >
__cuda_callable__
constexpr bool
operator==( const Double< T >& A, const Quad< T >& B );

template< typename T >
__cuda_callable__
constexpr bool
operator==( const Quad< T >& A, const Quad< T >& B );

//NOT EQUAL

template< typename T, typename U, std::enable_if_t< std::is_arithmetic_v< U >, int > = 0 >
__cuda_callable__
constexpr bool
operator!=( const Quad< T >& A, const U& b );

template< typename T, typename U, std::enable_if_t< std::is_arithmetic_v< U >, int > = 0 >
__cuda_callable__
constexpr bool
operator!=( const U& a, const Quad< T >& B );

template< typename T >
__cuda_callable__
constexpr bool
operator!=( const Quad< T >& A, const Double< T >& B );

template< typename T >
__cuda_callable__
constexpr bool
operator!=( const Double< T >& A, const Quad< T >& B );

template< typename T >
__cuda_callable__
constexpr bool
operator!=( const Quad< T >& A, const Quad< T >& B );

//LESS THAN

template< typename T, typename U, std::enable_if_t< std::is_arithmetic_v< U >, int > = 0 >
__cuda_callable__
constexpr bool
operator<( const Quad< T >& A, const U& b );

template< typename T, typename U, std::enable_if_t< std::is_arithmetic_v< U >, int > = 0 >
__cuda_callable__
constexpr bool
operator<( const U& a, const Quad< T >& B );

template< typename T >
__cuda_callable__
constexpr bool
operator<( const Quad< T >& A, const Double< T >& B );

template< typename T >
__cuda_callable__
constexpr bool
operator<( const Double< T >& A, const Quad< T >& B );

template< typename T >
__cuda_callable__
constexpr bool
operator<( const Quad< T >& A, const Quad< T >& B );


//GREATER THAN

template< typename T, typename U, std::enable_if_t< std::is_arithmetic_v< U >, int > = 0 >
__cuda_callable__
constexpr bool
operator>( const Quad< T >& A, const U& b );

template< typename T, typename U, std::enable_if_t< std::is_arithmetic_v< U >, int > = 0 >
__cuda_callable__
constexpr bool
operator>( const U& a, const Quad< T >& B );

template< typename T >
__cuda_callable__
constexpr bool
operator>( const Quad< T >& A, const Double< T >& B );

template< typename T >
__cuda_callable__
constexpr bool
operator>( const Double< T >& A, const Quad< T >& B );

template< typename T >
__cuda_callable__
constexpr bool
operator>( const Quad< T >& A, const Quad< T >& B );

//LESS OR EQUAL

template< typename T, typename U, std::enable_if_t< std::is_arithmetic_v< U >, int > = 0 >
__cuda_callable__
constexpr bool
operator<=( const Quad< T >& A, const U& b );

template< typename T, typename U, std::enable_if_t< std::is_arithmetic_v< U >, int > = 0 >
__cuda_callable__
constexpr bool
operator<=( const U& a, const Quad< T >& B );

template< typename T >
__cuda_callable__
constexpr bool
operator<=( const Quad< T >& A, const Double< T >& B );

template< typename T >
__cuda_callable__
constexpr bool
operator<=( const Double< T >& A, const Quad< T >& B );

template< typename T >
__cuda_callable__
constexpr bool
operator<=( const Quad< T >& A, const Quad< T >& B );

//GREATER THAN

template< typename T, typename U, std::enable_if_t< std::is_arithmetic_v< U >, int > = 0 >
__cuda_callable__
constexpr bool
operator>=( const Quad< T >& A, const U& b );

template< typename T, typename U, std::enable_if_t< std::is_arithmetic_v< U >, int > = 0 >
__cuda_callable__
constexpr bool
operator>=( const U& a, const Quad< T >& B );

template< typename T >
__cuda_callable__
constexpr bool
operator>=( const Quad< T >& A, const Double< T >& B );

template< typename T >
__cuda_callable__
constexpr bool
operator>=( const Double< T >& A, const Quad< T >& B );

template< typename T >
__cuda_callable__
constexpr bool
operator>=( const Quad< T >& A, const Quad< T >& B );

// --------------- MIN/MAX ----------------------
// Quad - U
template< typename T, typename U, std::enable_if_t< std::is_arithmetic_v< U >, int > = 0 >
__cuda_callable__
constexpr Quad< T >
min( const Quad< T >& a, const U& b );

template< typename T, typename U, std::enable_if_t< std::is_arithmetic_v< U >, int > = 0 >
__cuda_callable__
constexpr Quad< T >
min( const U& a, const Quad< T >& b );

template< typename T, typename U, std::enable_if_t< std::is_arithmetic_v< U >, int > = 0 >
__cuda_callable__
constexpr Quad< T >
max( const Quad< T >& a, const U& b );

template< typename T, typename U, std::enable_if_t< std::is_arithmetic_v< U >, int > = 0 >
__cuda_callable__
constexpr Quad< T >
max( const U& a, const Quad< T >& b );

// Quad - Double
template< typename T >
__cuda_callable__
constexpr Quad< T >
min( const Quad< T >& a, const Double< T >& b );

template< typename T >
__cuda_callable__
constexpr Quad< T >
min( const Double< T >& a, const Quad< T >& b );

template< typename T >
__cuda_callable__
constexpr Quad< T >
max( const Quad< T >& a, const Double< T >& b );

template< typename T >
__cuda_callable__
constexpr Quad< T >
max( const Double< T >& a, const Quad< T >& b );

//Quad - Quad
template< typename T >
__cuda_callable__
constexpr Quad< T >
min( const Quad< T >& a, const Quad< T >& b );

template< typename T >
__cuda_callable__
constexpr Quad< T >
max( const Quad< T >& a, const Quad< T >& b );

template< typename T, typename U >
__cuda_callable__
constexpr Quad< std::common_type_t< T, U > >
min( const Quad< T >& a, const Quad< U >& b );

template< typename T, typename U >
__cuda_callable__
constexpr Quad< std::common_type_t< T, U > >
max( const Quad< T >& a, const Quad< U >& b );
// Three-way Quad min/max declarations
template< typename T >
__cuda_callable__
constexpr Quad< T >
min( const Quad< T >& a, const Quad< T >& b, const Quad< T >& c );

template< typename T >
__cuda_callable__
constexpr Quad< T >
max( const Quad< T >& a, const Quad< T >& b, const Quad< T >& c );

//TODO: argMin, argMax, argAbsMin, argAbsMax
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
pow( const Quad< T >& A, const Quad< T >& B );

template< typename T >
__cuda_callable__
constexpr Quad< T >
npwr( const Quad< T >& A, int n );

template< typename T >
__cuda_callable__
constexpr Quad< T >
exp( const Quad< T >& A );

//EXP AND LOG

// Quad<T> * (2.0 ^ exp)
template< typename T >
__cuda_callable__
constexpr Quad< T >
ldexp( const Quad< T >& A, int n );

template< typename T >
__cuda_callable__
constexpr Quad< T >
log( const Quad< T >& A );

template< typename T >
__cuda_callable__
constexpr Quad< T >
log2( const Quad< T >& A );

template< typename T >
__cuda_callable__
constexpr Quad< T >
log10( const Quad< T >& A );

//SQRT AND NROOT

template< typename T >
__cuda_callable__
constexpr Quad< T >
sqrt( const Quad< T >& A );

template< typename T >
__cuda_callable__
constexpr Quad< T >
nroot( const Quad< T >& A, int n );

template< typename T >
__cuda_callable__
constexpr Quad< T >
cbrt( const Quad< T >& A);
//-------------GONIOMETRIC FUNCTIONS--------------

template< typename T >
__cuda_callable__
constexpr Quad< T >
sin( const Quad< T >& A );

template< typename T >
__cuda_callable__
constexpr Quad< T >
cos( const Quad< T >& A );

template< typename T >
__cuda_callable__
constexpr Quad< T >
tan( const Quad< T >& A );

template< typename T >
__cuda_callable__
constexpr twoQ< T >
sincos( const Quad< T >& a );

template< typename T >
__cuda_callable__
constexpr Quad< T >
asin( const Quad< T >& a );

template< typename T >
__cuda_callable__
constexpr Quad< T >
acos( const Quad< T >& a );

template< typename T >
__cuda_callable__
Quad< T >
atan( const Quad< T >& a );

template< typename T >
__cuda_callable__
constexpr Quad< T >
sinh( const Quad< T >& a );

template< typename T >
__cuda_callable__
constexpr Quad< T >
cosh( const Quad< T >& a );

template< typename T >
__cuda_callable__
constexpr Quad< T >
tanh( const Quad< T >& a );

template< typename T >
__cuda_callable__
constexpr twoQ< T >
sincosh( const Quad< T >& a );

template< typename T >
__cuda_callable__
constexpr Quad< T >
asinh( const Quad< T >& a );

template< typename T >
__cuda_callable__
constexpr Quad< T >
acosh( const Quad< T >& a );

template< typename T >
__cuda_callable__
constexpr Quad< T >
atanh( const Quad< T >& a );

//-------------I/O functions--------------
template< typename T >
std::ostream&
operator<<( std::ostream& os, const Quad< T >& QD );

__cuda_callable__
inline void
append_expn_Quad( std::string& str, int expn );

__cuda_callable__
inline void
round_string_Quad( char* s, int precision, int* offset );

//----------------HELP FUNCTIONS------------------
template< typename T >
__cuda_callable__
constexpr T
to_T( const Quad< T >& A );

template< typename T >
__cuda_callable__
constexpr int
to_int( const Quad< T >& A );

template< typename T >
__cuda_callable__
constexpr inline Quad< T >
nint( const Quad< T >& A );
// Helper to determine the higher precision type
template<typename T, typename U>
using higher_precision_t = std::conditional_t<sizeof(T) >= sizeof(U), T, U>;

#define BINARY_OP_Q_F_Q_D(OP_NAME, OP) \
template<typename T, typename U> \
__cuda_callable__ \
constexpr Quad<higher_precision_t<T, U>> \
OP_NAME(const Quad<T>& a, const Quad<U>& b) { \
    using R = higher_precision_t<T, U>; \
    R a_combined = static_cast<R>(a[0]) + static_cast<R>(a[1]); \
    R b_combined = static_cast<R>(b[0]) + static_cast<R>(b[1]); \
    return Quad<R>(a_combined OP b_combined); \
}

// For comparison operations returning bool
#define BINARY_CMP_Q_F_Q_D(OP_NAME, OP) \
template<typename T, typename U> \
__cuda_callable__ \
constexpr bool \
OP_NAME(const Quad<T>& a, const Quad<U>& b) { \
    using R = higher_precision_t<T, U>; \
    R a_combined = static_cast<R>(a[0]) + static_cast<R>(a[1]); \
    R b_combined = static_cast<R>(b[0]) + static_cast<R>(b[1]); \
    return a_combined OP b_combined; \
}

// Then use these macros to define all operators:
BINARY_OP_Q_F_Q_D(operator+, +)
BINARY_OP_Q_F_Q_D(operator-, -)
BINARY_OP_Q_F_Q_D(operator*, *)
BINARY_OP_Q_F_Q_D(operator/, /)

BINARY_CMP_Q_F_Q_D(operator==, ==)
BINARY_CMP_Q_F_Q_D(operator!=, !=)
BINARY_CMP_Q_F_Q_D(operator<, <)
BINARY_CMP_Q_F_Q_D(operator>, >)
BINARY_CMP_Q_F_Q_D(operator<=, <=)
BINARY_CMP_Q_F_Q_D(operator>=, >=)

#undef BINARY_OP_Q_F_Q_D
#undef BINARY_CMP_Q_F_Q_D
}  //namespace TNL::Arithmetics

namespace TNL {

using Arithmetics::max;
using Arithmetics::min;
using Arithmetics::abs;
using Arithmetics::inv;
using Arithmetics::floor;
using Arithmetics::ceil;
using Arithmetics::ldexp;

// Power and root functions
using Arithmetics::npwr;
using Arithmetics::sqr;
using Arithmetics::sqrt;
using Arithmetics::nroot;
using Arithmetics::cbrt;
using Arithmetics::pow;

// Exponential and logarithmic
using Arithmetics::exp;
using Arithmetics::log;
using Arithmetics::log2;
using Arithmetics::log10;

// Trigonometric functions
using Arithmetics::sin;
using Arithmetics::cos;
using Arithmetics::tan;
using Arithmetics::asin;
using Arithmetics::acos;
using Arithmetics::atan;

// Hyperbolic functions
using Arithmetics::sinh;
using Arithmetics::cosh;
using Arithmetics::tanh;
using Arithmetics::asinh;
using Arithmetics::acosh;
using Arithmetics::atanh;

// Operators
using Arithmetics::operator+;
using Arithmetics::operator-;
using Arithmetics::operator*;
using Arithmetics::operator/;
using Arithmetics::operator==;
using Arithmetics::operator!=;
using Arithmetics::operator<;
using Arithmetics::operator>;
using Arithmetics::operator<=;
using Arithmetics::operator>=;

}

namespace std {
template< typename T >
struct numeric_limits< TNL::Arithmetics::Quad< T > > : public numeric_limits< T >
{};
}  // namespace std

namespace TNL {
template< typename T >
struct IsScalarType< Arithmetics::Quad< T > > : public std::true_type
{};
}  // namespace TNL
namespace TNL::Arithmetics {
template<typename T>
struct is_tnl_arithmetic : std::false_type {};

template<typename T>
struct is_tnl_arithmetic<Double<T>> : std::true_type {};

template<typename T>
inline constexpr bool is_tnl_arithmetic_v = is_tnl_arithmetic<T>::value;

template<typename T>
struct is_tnl_arithmetic<Quad<T>> : std::true_type {};
}
#ifdef HAVE_MPI
namespace TNL::MPI {
template< typename T >
struct TypeResolver< Arithmetics::Quad< T > > : public TypeResolver< T >
{};
}  // namespace TNL::MPI
#endif

#include <TNL/Arithmetics/Quad.hpp>
#include <TNL/Arithmetics/QuadConst.hpp>
#include <TNL/Arithmetics/QuadGonio.h>
#include <TNL/Arithmetics/QuadIO.h>
#endif
