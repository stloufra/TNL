// SPDX-FileComment: This file is part of TNL - Template Numerical Library (https://tnl-project.org/)
// SPDX-License-Identifier: MIT

/***
 * Authors:
 * Oberhuber Tomas, tomas.oberhuber@fjfi.cvut.cz
 * Stloukal Frantisek, fstlouka@cern.ch
 */

   #ifndef TNL_Arithmetics_DOUBLE_H
   #define TNL_Arithmetics_DOUBLE_H

   #pragma once

#include "Quad.h"

#include <cmath>
   #include <cstdio>
   #include <iostream>
   #include <string>
   #include <TNL/Backend/Macros.h>
   #include <TNL/Math.h>
   #include <TNL/MPI/getDataType.h>
   #include <TNL/Arithmetics/errorFreeOPs.h>
   #include <limits>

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
struct twoD;

template< typename T = double >
static constexpr T _nan = std::numeric_limits< T >::quiet_NaN();
template< typename T = double >
static constexpr T _inf = std::numeric_limits< T >::infinity();

template< typename T >
class alignas( 2 * sizeof( T ) ) Double
{
   static_assert( std::is_same_v< T, float > || std::is_same_v< T, double >,
                  "Double<T> can only be instantiated with float or double." );

private:
   T data[ 2 ];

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

   //-----DEFINED IN DOUBLECONSTANTS.HPP-----

   __host__
   __device__
   static constexpr Double< T >
   _e();
   __host__
   __device__
   static constexpr Double< T >
   _log2();
   __host__
   __device__
   static constexpr Double< T >
   _log10();

   __host__
   __device__
   static constexpr Double< T >
   _nan();
   __host__
   __device__
   static constexpr Double< T >
   _inf();

   __host__
   __device__
   static constexpr Double< T >
   _2pi();
   __host__
   __device__
   static constexpr Double< T >
   _pi();
   __host__
   __device__
   static constexpr Double< T >
   _pi2();
   __host__
   __device__
   static constexpr Double< T >
   _pi4();
   __host__
   __device__
   static constexpr Double< T >
   _pi16();
   __host__
   __device__
   static constexpr Double< T >
   _3pi4();
   __host__
   __device__
   static constexpr Double< T >
   sin_table( int idx );
   __host__
   __device__
   static constexpr Double< T >
   cos_table( int idx );

   __host__
   __device__
   static constexpr T
   _eps();
   __host__
   __device__
   static constexpr Double< T >
   _inv_factor( int idx );

   //----------ASSIGN AND COPY----------------

   __cuda_callable__
   constexpr Double() = default;

   __cuda_callable__
   constexpr Double( T hi, T lo );

   __cuda_callable__
   constexpr Double( int );

   template<typename U,
             std::enable_if_t<std::is_same_v<U, float>, int> = 0>
    __cuda_callable__
    constexpr Double(U rhs);

    template<typename U,
             std::enable_if_t<std::is_same_v<U, double>, int> = 0>
    __cuda_callable__
    constexpr Double(U rhs);

   __cuda_callable__
   constexpr Double( const Double& other ) = default;
   __cuda_callable__
   constexpr Double( Double&& other ) noexcept = default;

   template< typename U >
   __cuda_callable__
   constexpr Double( const Double< U >& Other );

   __cuda_callable__
   constexpr Double&
   operator=( const Double& other ) = default;
   __cuda_callable__
   constexpr Double&
   operator=( Double&& other ) noexcept = default;
   template< typename U >
   __cuda_callable__
   constexpr Double&
   operator=( const Double< U >& Other );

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
   constexpr static Double< T >
   add( T a, T b );

   __cuda_callable__
   constexpr static Double< T >
   ieee_add( const Double< T >& a, const Double< T >& b );

   __cuda_callable__
   constexpr static Double< T >
   sloppy_add( const Double< T >& a, const Double< T >& b );

   template< typename U >
   __cuda_callable__
   constexpr Double< T >&
   operator+=( const U& a );

   __cuda_callable__
   constexpr Double< T >&
   operator+=( const Double< T >& A );

   template< typename U >
   __cuda_callable__
   constexpr Double< T >&
   operator-=( const U& a );

   __cuda_callable__
   constexpr Double< T >&
   operator-=( const Double< T >& A );
   //UNARY MINUS
   __cuda_callable__
   constexpr Double< T >
   operator+() const;

   //UNARY MINUS
   __cuda_callable__
   constexpr Double< T >
   operator-() const;

   //--------------SELF MULT AND DIVS-------------
   template< typename U >
   __cuda_callable__
   constexpr Double< T >&
   operator*=( const U& a );

   __cuda_callable__
   constexpr Double< T >&
   operator*=( const Double< T >& A );

   template< typename U >
   __cuda_callable__
   constexpr Double< T >&
   operator/=( const U& a );

   __cuda_callable__
   constexpr Double< T >&
   operator/=( const Double< T >& A );

       __cuda_callable__
   constexpr static Double< T >
   sloppy_div( const Double< T >& A, const Double< T >& B );

   __cuda_callable__
   constexpr static Double< T >
   accurate_div( const Double< T >& A, const Double< T >& B );

#define SELF_ASSIGN_OP_D_F_D_D(OP_NAME, OP) \
   template<typename U> \
   __cuda_callable__ \
   constexpr Double<T>& \
   OP_NAME(const Double<U>& other);\

    SELF_ASSIGN_OP_D_F_D_D(operator+=, +=)
   SELF_ASSIGN_OP_D_F_D_D(operator-=, -=)
   SELF_ASSIGN_OP_D_F_D_D(operator*=, *=)
   SELF_ASSIGN_OP_D_F_D_D(operator/=, /=)
#undef SELF_ASSIGN_OP_D_F_D_D

   //--------------HELP FUNCTIONS-------------

   __cuda_callable__
   static void
   error( const char* msg );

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
   constexpr
   operator bool() const
   {
      return ! is_zero();
   }

};  //------------------------END OF DEFINITION Double<T>---------------------

template< typename T >
__cuda_callable__
constexpr Double< T >
abs( const Double< T >& A );

template< typename T >
__cuda_callable__
constexpr Double< T >
inv( const Double< T >& A );

template< typename T >
__cuda_callable__
constexpr Double< T >
floorD( const Double< T >& A );

template< typename T >
__cuda_callable__
constexpr Double< T >
ceilD( const Double< T >& A );

template< typename T >
__cuda_callable__
constexpr int
floor( const Double< T >& A );

template< typename T >
__cuda_callable__
constexpr int
ceil( const Double< T >& A );

// --------------- ADDITION --------------

template< typename T, typename U, std::enable_if_t< std::is_arithmetic_v< U > , int > = 0 >
__cuda_callable__
constexpr Double< T >
operator+( const Double< T >& A, const U& b );

template< typename T, typename U, std::enable_if_t< std::is_arithmetic_v< U > , int > = 0 >
__cuda_callable__
constexpr Double< T >
operator+( const U& b, const Double< T >& A );

template< typename T >
__cuda_callable__
constexpr Double< T >
operator+( const Double< T >& A, const Double< T >& B );

// --------------- SUBTRACTION -------------

template< typename T, typename U, std::enable_if_t< std::is_arithmetic_v< U > , int > = 0 >
__cuda_callable__
constexpr Double< T >
operator-( const Double< T >& A, const U& b );

template< typename T, typename U, std::enable_if_t< std::is_arithmetic_v< U > , int > = 0 >
__cuda_callable__
constexpr Double< T >
operator-( const U& b, const Double< T >& A );

template< typename T >
__cuda_callable__
constexpr Double< T >
operator-( const Double< T >& A, const Double< T >& B );

// ------------- MULTIPLICATION ------------

// Double<T> * T,where T is a power of 2.
template< typename T >
__cuda_callable__
constexpr Double< T >
mul_pwr2( const Double< T >& A, T b );

template< typename T, typename U, std::enable_if_t< std::is_arithmetic_v< U > , int > = 0 >
__cuda_callable__
constexpr Double< T >
operator*( const Double< T >& A, const U& b );

template< typename T, typename U, std::enable_if_t< std::is_arithmetic_v< U > , int > = 0 >
__cuda_callable__
constexpr Double< T >
operator*( const U& b, const Double< T >& A );

template< typename T >
__cuda_callable__
constexpr Double< T >
operator*( const Double< T >& A, const Double< T >& B );

// ------------- DIVISION ---------------

template< typename T, typename U, std::enable_if_t< std::is_arithmetic_v< U > , int > = 0 >
__cuda_callable__
constexpr Double< T >
operator/( const Double< T >& A, const U& b );

template< typename T, typename U, std::enable_if_t< std::is_arithmetic_v< U > , int > = 0 >
__cuda_callable__
constexpr Double< T >
operator/( const U& b, const Double< T >& A );

template< typename T >
__cuda_callable__
constexpr Double< T >
operator/( const Double< T >& A, const Double< T >& B );

//-----------------COMPARISON-----------------
//EQUALITY

template< typename T, typename U, std::enable_if_t< std::is_arithmetic_v< U > , int > = 0 >
__cuda_callable__
constexpr bool
operator==( const Double< T >& a, const U& b );

template< typename T, typename U, std::enable_if_t< std::is_arithmetic_v< U > , int > = 0 >
__cuda_callable__
constexpr bool
operator==( const U& a, const Double< T >& b );

template< typename T >
__cuda_callable__
constexpr bool
operator==( const Double< T >& a, const Double< T >& b );

//LESS OR EQUAL

template< typename T, typename U, std::enable_if_t< std::is_arithmetic_v< U > , int > = 0 >
__cuda_callable__
constexpr bool
operator<=( const Double< T >& a, const U& b );

template< typename T, typename U, std::enable_if_t< std::is_arithmetic_v< U > , int > = 0 >
__cuda_callable__
constexpr bool
operator<=( const U& a, const Double< T >& b );

template< typename T >
__cuda_callable__
constexpr bool
operator<=( const Double< T >& a, const Double< T >& b );

//GREATER OR EQUAL

template< typename T, typename U, std::enable_if_t< std::is_arithmetic_v< U > , int > = 0 >
__cuda_callable__
constexpr bool
operator>=( const Double< T >& a, const U& b );

template< typename T, typename U, std::enable_if_t< std::is_arithmetic_v< U > , int > = 0 >
__cuda_callable__
constexpr bool
operator>=( const U& a, const Double< T >& b );

template< typename T >
__cuda_callable__
constexpr bool
operator>=( const Double< T >& a, const Double< T >& b );

//LESS THAN

template< typename T, typename U, std::enable_if_t< std::is_arithmetic_v< U > , int > = 0 >
__cuda_callable__
constexpr bool
operator<( const Double< T >& a, const U& b );

template< typename T, typename U, std::enable_if_t< std::is_arithmetic_v< U > , int > = 0 >
__cuda_callable__
constexpr bool
operator<( const U& a, const Double< T >& b );

template< typename T >
__cuda_callable__
constexpr bool
operator<( const Double< T >& a, const Double< T >& b );

//GREATER THAN

template< typename T, typename U, std::enable_if_t< std::is_arithmetic_v< U > , int > = 0 >
__cuda_callable__
constexpr bool
operator>( const Double< T >& a, const U& b );

template< typename T, typename U, std::enable_if_t< std::is_arithmetic_v< U > , int > = 0 >
__cuda_callable__
constexpr bool
operator>( const U& a, const Double< T >& b );

template< typename T >
__cuda_callable__
constexpr bool
operator>( const Double< T >& a, const Double< T >& b );

//NOT EQUAL

template< typename T, typename U, std::enable_if_t< std::is_arithmetic_v< U > , int > = 0 >
__cuda_callable__
constexpr bool
operator!=( const Double< T >& a, const U& b );

template< typename T, typename U, std::enable_if_t< std::is_arithmetic_v< U > , int > = 0 >
__cuda_callable__
constexpr bool
operator!=( const U& a, const Double< T >& b );

template< typename T >
__cuda_callable__
constexpr bool
operator!=( const Double< T >& a, const Double< T >& b );

//MIN / MAX

template< typename T, typename U, std::enable_if_t< std::is_arithmetic_v< U > , int > = 0 >
__cuda_callable__
constexpr Double< T >
min( const Double< T >& a, const U& b );

template< typename T, typename U, std::enable_if_t< std::is_arithmetic_v< U > , int > = 0 >
__cuda_callable__
constexpr Double< T >
min( const U& a, const Double< T >& b );

template< typename T, typename U >
__cuda_callable__
constexpr Double< std::common_type_t< T, U > >
min( const Double< T >& a, const Double< U >& b );

template< typename T, typename U, std::enable_if_t< std::is_arithmetic_v< U > , int > = 0 >
__cuda_callable__
constexpr Double< T >
max( const Double< T >& a, const U& b );

template< typename T, typename U, std::enable_if_t< std::is_arithmetic_v< U > , int > = 0 >
__cuda_callable__
constexpr Double< T >
max( const U& a, const Double< T >& b );

template< typename T, typename U >
__cuda_callable__
constexpr Double< std::common_type_t< T, U > >
max( const Double< T >& a, const Double< U >& b );

//TODO: argMin, argMax, argAbsMin, argAbsMax

//-----------------TRANSCENDENTAL-------------------

//SQR AND POWER

template< typename T >
__cuda_callable__
constexpr Double< T >
npwr( const Double< T >& A, int n );

template< typename T >
__cuda_callable__
constexpr Double< T >
sqr( const Double< T >& A );

template< typename T, typename U, std::enable_if_t< std::is_arithmetic_v< U > , int > = 0 >
__cuda_callable__
constexpr Double< T >
sqr( const U& a );

template< typename T >
__cuda_callable__
constexpr Double< T >
pow( const Double< T >& A, const Double< T >& B );

template< typename T >
__cuda_callable__
constexpr Double< T >
pow( const Double< T >& A, int n );

//SQRT AND NROOT

template< typename T >
__cuda_callable__
constexpr Double< T >
sqrt( const Double< T >& A );

template< typename T, typename U, std::enable_if_t< std::is_arithmetic_v< U > , int > = 0 >
__cuda_callable__
constexpr Double< T >
sqrt( U d );

template< typename T >
__cuda_callable__
constexpr Double< T >
nroot( const Double< T >& A, int n );

template< typename T >
__cuda_callable__
constexpr Double< T >
cbrt( const Double< T >& A);
//EXP AND LOG

// Double<T> * (2.0 ^ exp)
template< typename T >
__cuda_callable__
constexpr Double< T >
ldexp( const Double< T >& A, int exp );

template< typename T >
__cuda_callable__
constexpr Double< T >
exp( const Double< T >& A );

template< typename T >
__cuda_callable__
constexpr Double< T >
log( const Double< T >& A );

template< typename T >
__cuda_callable__
constexpr Double< T >
log2( const Double< T >& A );

template< typename T >
__cuda_callable__
constexpr
Double< T >
log10( const Double< T >& A );
//-------------GONIOMETRIC FUNCTIONS--------------

template< typename T >
__cuda_callable__
constexpr Double< T >
sin( const Double< T >& A );

template< typename T >
__cuda_callable__
constexpr Double< T >
cos( const Double< T >& A );

template< typename T >
__cuda_callable__
constexpr Double< T >
tan( const Double< T >& A );

template< typename T >
__cuda_callable__
constexpr twoD< T >
sincos( const Double< T >& a );

template< typename T >
__cuda_callable__
constexpr Double< T >
asin( const Double< T >& a );

template< typename T >
__cuda_callable__
constexpr Double< T >
acos( const Double< T >& a );

template< typename T >
__cuda_callable__
Double< T >
atan( const Double< T >& a );
template< typename T >
__cuda_callable__
constexpr Double< T >
atan2( const Double< T >& y, const Double< T >& x );

template< typename T >
__cuda_callable__
constexpr Double< T >
sinh( const Double< T >& a );

template< typename T >
__cuda_callable__
constexpr Double< T >
cosh( const Double< T >& a );

template< typename T >
__cuda_callable__
constexpr Double< T >
tanh( const Double< T >& a );

template< typename T >
__cuda_callable__
constexpr twoD< T >
sincosh( const Double< T >& a );

template< typename T >
__cuda_callable__
constexpr Double< T >
asinh( const Double< T >& a );

template< typename T >
__cuda_callable__
constexpr Double< T >
acosh( const Double< T >& a );

template< typename T >
__cuda_callable__
constexpr Double< T >
atanh( const Double< T >& a );

//-------------I/O functions--------------
template< typename T >
std::ostream&
operator<<( std::ostream& os, const Double< T >& DD );

__cuda_callable__
inline void
append_expn( std::string& str, int expn );

__cuda_callable__
inline void
round_string( char* s, int precision, int* offset );

//----------------HELP FUNCTIONS------------------
template< typename T >
__cuda_callable__
constexpr T
to_T( const Double< T >& A );

template< typename T >
__cuda_callable__
constexpr int
to_int( const Double< T >& A );

template< typename T >
__cuda_callable__
constexpr __tnl_inline__ Double< T >
nint( const Double< T >& A );

// Helper to determine the higher precision type
template<typename T, typename U>
using higher_precision_t = std::conditional_t<sizeof(T) >= sizeof(U), T, U>;;

// For operations returning Double<higher_precision_t<T,U>>
#define BINARY_OP_D_F_D_D(OP_NAME, OP) \
template<typename T, typename U> \
__cuda_callable__ \
constexpr Double<higher_precision_t<T, U>> \
OP_NAME(const Double<T>& a, const Double<U>& b) { \
    using R = higher_precision_t<T, U>; \
    R a_combined = static_cast<R>(a[0]) + static_cast<R>(a[1]); \
    R b_combined = static_cast<R>(b[0]) + static_cast<R>(b[1]); \
    return Double<R>(a_combined OP b_combined); \
}

// For comparison operations returning bool
#define BINARY_CMP_D_F_D_D(OP_NAME, OP) \
template<typename T, typename U> \
__cuda_callable__ \
constexpr bool \
OP_NAME(const Double<T>& a, const Double<U>& b) { \
    using R = higher_precision_t<T, U>; \
    R a_combined = static_cast<R>(a[0]) + static_cast<R>(a[1]); \
    R b_combined = static_cast<R>(b[0]) + static_cast<R>(b[1]); \
    return a_combined OP b_combined; \
}

// Then use these macros to define all operators:
BINARY_OP_D_F_D_D(operator+, +)
BINARY_OP_D_F_D_D(operator-, -)
BINARY_OP_D_F_D_D(operator*, *)
BINARY_OP_D_F_D_D(operator/, /)

BINARY_CMP_D_F_D_D(operator==, ==)
BINARY_CMP_D_F_D_D(operator!=, !=)
BINARY_CMP_D_F_D_D(operator<, <)
BINARY_CMP_D_F_D_D(operator>, >)
BINARY_CMP_D_F_D_D(operator<=, <=)
BINARY_CMP_D_F_D_D(operator>=, >=)

#undef BINARY_OP_D_F_D_D
#undef BINARY_CMP_D_F_D_D
}  // namespace TNL::Arithmetics

namespace TNL {

using TNL::Arithmetics::max;
using TNL::Arithmetics::min;
using TNL::Arithmetics::abs;
using TNL::Arithmetics::inv;
using TNL::Arithmetics::floor;
using TNL::Arithmetics::ceil;
using TNL::Arithmetics::ldexp;

// Power and root functions
using TNL::Arithmetics::npwr;
using TNL::Arithmetics::sqr;
using TNL::Arithmetics::sqrt;
using TNL::Arithmetics::nroot;
using TNL::Arithmetics::cbrt;
using TNL::Arithmetics::pow;

// Exponential and logarithmic
using TNL::Arithmetics::exp;
using TNL::Arithmetics::log;
using TNL::Arithmetics::log2;
using TNL::Arithmetics::log10;

// Trigonometric functions
using TNL::Arithmetics::sin;
using TNL::Arithmetics::cos;
using TNL::Arithmetics::tan;
using TNL::Arithmetics::asin;
using TNL::Arithmetics::acos;
using TNL::Arithmetics::atan;
using TNL::Arithmetics::atan2;

// Hyperbolic functions
using TNL::Arithmetics::sinh;
using TNL::Arithmetics::cosh;
using TNL::Arithmetics::tanh;
using TNL::Arithmetics::asinh;
using TNL::Arithmetics::acosh;
using TNL::Arithmetics::atanh;

// Operators
using TNL::Arithmetics::operator+;
using TNL::Arithmetics::operator-;
using TNL::Arithmetics::operator*;
using TNL::Arithmetics::operator/;
using TNL::Arithmetics::operator==;
using TNL::Arithmetics::operator!=;
using TNL::Arithmetics::operator<;
using TNL::Arithmetics::operator>;
using TNL::Arithmetics::operator<=;
using TNL::Arithmetics::operator>=;

}

namespace std {
template< typename T >
struct numeric_limits< TNL::Arithmetics::Double< T > > : public numeric_limits< T >
{};
}  // namespace std

namespace TNL {
template< typename T >
struct IsScalarType< Arithmetics::Double< T > > : public std::true_type
{};
}  // namespace TNL

#ifdef HAVE_MPI
namespace TNL::MPI {
template< typename T >
struct TypeResolver< Arithmetics::Double< T > > : public TypeResolver< T >
{};
}  // namespace TNL::MPI
#endif

template< typename Test, template< typename... > class Ref >
struct is_instantiation_of : std::false_type
{};

template< template< typename... > class Ref, typename... Args >
struct is_instantiation_of< Ref< Args... >, Ref > : std::true_type
{};

#include <TNL/Arithmetics/DoubleConst.hpp>
#include <TNL/Arithmetics/DoubleIO.h>
#include <TNL/Arithmetics/DoubleGonio.h>
#include <TNL/Arithmetics/Double.hpp>
#include <TNL/Arithmetics/DoubleTNLcomp.h>

#endif  //TNL_Arithmetics_DOUBLE_H
