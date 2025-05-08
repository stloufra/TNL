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

   #define DOUBLE_SPLITTER 134217729.0                // = 2^27 + 1
   #define DOUBLE_SPLIT_THRESH 6.69692879491417e+299  // = 2^996 (1023-27)
   #define FLOAT_SPLITTER 4097.0                      // = 2^12 + 1
   #define FLOAT_SPLIT_THRESH 4.15383748682786e+34    // = 2^115 (127-12)

   #include <cmath>
   #include <cstdio>
   #include <iostream>
   #include <string>
   #include <TNL/Backend/Macros.h>
   #include <TNL/Math.h>
   #include <TNL/MPI/getDataType.h>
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

//TODO: FMS

//constxepr234
//tnl cxx

//solid object-oriented

/*namespace std {

  template <typename T>
  class numeric_limits<TNL::Arithmetics::Double<T>> : public numeric_limits<double> {
  public:
    static const int digits = 104;
    static const int digits10 = 31;

    inline static constexpr double Splitter() {
       if constexpr (std::is_same<T, double>::value)
       {
          return 134217729.0;
       }
       else if constexpr (std::is_same<T, float>::value)
       {
          return 4097.0;
       }
     }

    inline static constexpr double Threshold() {
       if constexpr (std::is_same<T, double>::value)
       {
          return 6.69692879491417e+299;
       }
       else if constexpr (std::is_same<T, float>::value)
       {
          return 4.15383748682786e+34;
       }
     }
  };
}*/

namespace TNL::Arithmetics {

template< typename T >
struct rne
{
   T sum;
   T error;
};

template< typename T >
struct twoD;

template< typename T = double >  //todo remove double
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
   //__cuda_callable__
   //Double( u_int32_t );
   __cuda_callable__
   constexpr Double( float rhs );
   __cuda_callable__
   constexpr Double( double rhs );

   __cuda_callable__
   constexpr Double( const Double& other ) = default;
   __cuda_callable__
   constexpr Double( Double&& other ) noexcept = default;
   template< typename U >
   __cuda_callable__
   constexpr Double( const Double< U >& other );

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

   /*__cuda_callable__
   constexpr Double&
   operator=( const float& other );

   __cuda_callable__
   constexpr Double&
   operator=( const double& other );

   __cuda_callable__
   constexpr Double&
   operator=( const int& other );*/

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

   //--------------HELP FUNCTIONS-------------

   /* double-double + double-double */
   __cuda_callable__
   constexpr static Double< T >
   add( T a, T b );

   __cuda_callable__
   constexpr static Double< T >
   ieee_add( const Double< T >& a, const Double< T >& b );

   __cuda_callable__
   constexpr static Double< T >
   sloppy_add( const Double< T >& a, const Double< T >& b );

   __cuda_callable__
   constexpr static Double< T >
   sloppy_div( const Double< T >& A, const Double< T >& B );

   __cuda_callable__
   constexpr static Double< T >
   accurate_div( const Double< T >& A, const Double< T >& B );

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

//ADDITION

template< typename T, typename U, std::enable_if_t< std::is_arithmetic_v< U > || std::is_same_v< U, Double< T > >, int > = 0 >
__cuda_callable__
constexpr Double< T >
operator+( const Double< T >& A, const U& b );

template< typename T, typename U, std::enable_if_t< std::is_arithmetic_v< U > || std::is_same_v< U, Double< T > >, int > = 0 >
__cuda_callable__
constexpr Double< T >
operator+( const U& b, const Double< T >& A );

template< typename T >
__cuda_callable__
constexpr Double< T >
operator+( const Double< T >& A, const Double< T >& B );

//SUBTRACTION

template< typename T, typename U, std::enable_if_t< std::is_arithmetic_v< U > || std::is_same_v< U, Double< T > >, int > = 0 >
__cuda_callable__
constexpr Double< T >
operator-( const Double< T >& A, const U& b );

template< typename T, typename U, std::enable_if_t< std::is_arithmetic_v< U > || std::is_same_v< U, Double< T > >, int > = 0 >
__cuda_callable__
constexpr Double< T >
operator-( const U& b, const Double< T >& A );

template< typename T >
__cuda_callable__
constexpr Double< T >
operator-( const Double< T >& A, const Double< T >& B );

//MULTIPLICATION

template< typename T, typename U, std::enable_if_t< std::is_arithmetic_v< U > || std::is_same_v< U, Double< T > >, int > = 0 >
__cuda_callable__
constexpr Double< T >
operator*( const Double< T >& A, const U& b );

template< typename T, typename U, std::enable_if_t< std::is_arithmetic_v< U > || std::is_same_v< U, Double< T > >, int > = 0 >
__cuda_callable__
constexpr Double< T >
operator*( const U& b, const Double< T >& A );

template< typename T >
__cuda_callable__
constexpr Double< T >
operator*( const Double< T >& A, const Double< T >& B );

//DIVISION

template< typename T, typename U, std::enable_if_t< std::is_arithmetic_v< U > || std::is_same_v< U, Double< T > >, int > = 0 >
__cuda_callable__
constexpr Double< T >
operator/( const Double< T >& A, const U& b );

template< typename T, typename U, std::enable_if_t< std::is_arithmetic_v< U > || std::is_same_v< U, Double< T > >, int > = 0 >
__cuda_callable__
constexpr Double< T >
operator/( const U& b, const Double< T >& A );

template< typename T >
__cuda_callable__
constexpr Double< T >
operator/( const Double< T >& A, const Double< T >& B );

//-----------------COMPARISON-----------------
//EQUALITY

template< typename T, typename U, std::enable_if_t< std::is_arithmetic_v< U > || std::is_same_v< U, Double< T > >, int > = 0 >
__cuda_callable__
constexpr bool
operator==( const Double< T >& a, const U& b );

template< typename T, typename U, std::enable_if_t< std::is_arithmetic_v< U > || std::is_same_v< U, Double< T > >, int > = 0 >
__cuda_callable__
constexpr bool
operator==( const U& a, const Double< T >& b );

template< typename T >
__cuda_callable__
constexpr bool
operator==( const Double< T >& a, const Double< T >& b );

//LESS OR EQUAL

template< typename T, typename U, std::enable_if_t< std::is_arithmetic_v< U > || std::is_same_v< U, Double< T > >, int > = 0 >
__cuda_callable__
constexpr bool
operator<=( const Double< T >& a, const U& b );

template< typename T, typename U, std::enable_if_t< std::is_arithmetic_v< U > || std::is_same_v< U, Double< T > >, int > = 0 >
__cuda_callable__
constexpr bool
operator<=( const U& a, const Double< T >& b );

template< typename T >
__cuda_callable__
constexpr bool
operator<=( const Double< T >& a, const Double< T >& b );

//GREATER OR EQUAL

template< typename T, typename U, std::enable_if_t< std::is_arithmetic_v< U > || std::is_same_v< U, Double< T > >, int > = 0 >
__cuda_callable__
constexpr bool
operator>=( const Double< T >& a, const U& b );

template< typename T, typename U, std::enable_if_t< std::is_arithmetic_v< U > || std::is_same_v< U, Double< T > >, int > = 0 >
__cuda_callable__
constexpr bool
operator>=( const U& a, const Double< T >& b );

template< typename T >
__cuda_callable__
constexpr bool
operator>=( const Double< T >& a, const Double< T >& b );

//LESS THAN

template< typename T, typename U, std::enable_if_t< std::is_arithmetic_v< U > || std::is_same_v< U, Double< T > >, int > = 0 >
__cuda_callable__
constexpr bool
operator<( const Double< T >& a, const U& b );

template< typename T, typename U, std::enable_if_t< std::is_arithmetic_v< U > || std::is_same_v< U, Double< T > >, int > = 0 >
__cuda_callable__
constexpr bool
operator<( const U& a, const Double< T >& b );

template< typename T >
__cuda_callable__
constexpr bool
operator<( const Double< T >& a, const Double< T >& b );

//GREATER THAN

template< typename T, typename U, std::enable_if_t< std::is_arithmetic_v< U > || std::is_same_v< U, Double< T > >, int > = 0 >
__cuda_callable__
constexpr bool
operator>( const Double< T >& a, const U& b );

template< typename T, typename U, std::enable_if_t< std::is_arithmetic_v< U > || std::is_same_v< U, Double< T > >, int > = 0 >
__cuda_callable__
constexpr bool
operator>( const U& a, const Double< T >& b );

template< typename T >
__cuda_callable__
constexpr bool
operator>( const Double< T >& a, const Double< T >& b );

//NOT EQUAL

template< typename T, typename U, std::enable_if_t< std::is_arithmetic_v< U > || std::is_same_v< U, Double< T > >, int > = 0 >
__cuda_callable__
constexpr bool
operator!=( const Double< T >& a, const U& b );

template< typename T, typename U, std::enable_if_t< std::is_arithmetic_v< U > || std::is_same_v< U, Double< T > >, int > = 0 >
__cuda_callable__
constexpr bool
operator!=( const U& a, const Double< T >& b );

template< typename T >
__cuda_callable__
constexpr bool
operator!=( const Double< T >& a, const Double< T >& b );

//MIN / MAX

template< typename T, typename U, std::enable_if_t< std::is_arithmetic_v< U > || std::is_same_v< U, Double< T > >, int > = 0 >
__cuda_callable__
constexpr Double< T >
min( const Double< T >& a, const U& b );

template< typename T, typename U, std::enable_if_t< std::is_arithmetic_v< U > || std::is_same_v< U, Double< T > >, int > = 0 >
__cuda_callable__
constexpr Double< T >
min( const U& a, const Double< T >& b );

template< typename T, typename U >
__cuda_callable__
constexpr Double< std::common_type_t< T, U > >
min( const Double< T >& a, const Double< U >& b );

template< typename T, typename U, std::enable_if_t< std::is_arithmetic_v< U > || std::is_same_v< U, Double< T > >, int > = 0 >
__cuda_callable__
constexpr Double< T >
max( const Double< T >& a, const U& b );

template< typename T, typename U, std::enable_if_t< std::is_arithmetic_v< U > || std::is_same_v< U, Double< T > >, int > = 0 >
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

template< typename T, typename U, std::enable_if_t< std::is_arithmetic_v< U > || std::is_same_v< U, Double< T > >, int > = 0 >
__cuda_callable__
constexpr Double< T >
sqr( const U& a );

template< typename T >
__cuda_callable__
constexpr Double< T >
operator^( const Double< T >& A, int n );

template< typename T >
__cuda_callable__
constexpr Double< T >
operator^( const Double< T >& A, const Double< T >& B );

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

template< typename T, typename U, std::enable_if_t< std::is_arithmetic_v< U > || std::is_same_v< U, Double< T > >, int > = 0 >
__cuda_callable__
constexpr Double< T >
sqrt( U d );

template< typename T >
__cuda_callable__
constexpr Double< T >
nroot( const Double< T >& A, int n );

//EXP AND LOG

template< typename T >
__cuda_callable__
constexpr Double< T >
exp( const Double< T >& A );

template< typename T >
__cuda_callable__
constexpr Double< T >
log( const Double< T >& A );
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

// Double<T> * (2.0 ^ exp)
template< typename T >
__cuda_callable__
constexpr Double< T >
ldexp( const Double< T >& A, int exp );

// Double<T> * T,  where double is a power of 2.
template< typename T >
__cuda_callable__
constexpr Double< T >
mul_pwr2( const Double< T >& A, T b );

template< typename T >
__cuda_callable__
constexpr inline Double< T >
nint( const Double< T >& A );

//TODO: HALF AND INTO COMMON .H
//ulp chyba pri souctu zpet
//template< typename T = double, typename U = double >
template< typename T, typename U = T, std::enable_if_t< std::is_floating_point_v< T >, int > = 0 >
__cuda_callable__
constexpr rne< U >
split( T value );

/*template< typename T >
__cuda_callable__
void
zeroDouble( T* d );*/

//---------------------------------------------------

template< typename T, std::enable_if_t< std::is_floating_point_v< T > , int > = 0 >
__cuda_callable__
constexpr rne< T >
quick_two_sum( T a, T b );

template< typename T, std::enable_if_t< std::is_floating_point_v< T > , int > = 0 >
__cuda_callable__
constexpr rne< T >
quick_two_diff( T a, T b );

template< typename T, std::enable_if_t< std::is_floating_point_v< T > , int > = 0 >
__cuda_callable__
constexpr rne< T >
two_sum( T a, T b );

template< typename T, std::enable_if_t< std::is_floating_point_v< T > , int > = 0 >
__cuda_callable__
constexpr rne< T >
two_diff( T a, T b );

template< typename T, std::enable_if_t< std::is_floating_point_v< T > , int > = 0 >
__cuda_callable__
constexpr rne< T >
two_prod( T a, T b );

template< typename T, std::enable_if_t< std::is_floating_point_v< T > , int > = 0 >
__cuda_callable__
constexpr rne< T >
two_sqr( T a );

template< typename T, std::enable_if_t< std::is_floating_point_v< T > , int > = 0 >
__cuda_callable__
constexpr inline T
nint( T d );

template< typename T, std::enable_if_t< std::is_floating_point_v< T > , int > = 0 >
__cuda_callable__
constexpr inline T
aint( T d );

}  // namespace TNL::Arithmetics

namespace TNL {

// TODO: add all functions here
using TNL::Arithmetics::max;
using TNL::Arithmetics::min;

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
#endif  //TNL_Arithmetics_DOUBLE_H

#include <TNL/Arithmetics/DoubleConst.hpp>
#include <TNL/Arithmetics/DoubleIO.h>
#include <TNL/Arithmetics/DoubleGonio.h>
#include <TNL/Arithmetics/Double.hpp>
#include <TNL/Arithmetics/DoubleTNLcomp.h>

#undef DOUBLE_SPLITTER
#undef DOUBLE_SPLIT_THRESH
#undef FLOAT_SPLITTER
#undef FLOAT_SPLIT_THRESH
