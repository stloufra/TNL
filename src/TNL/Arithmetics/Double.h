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


#define DOUBLE_SPLITTER 134217729.0                  // = 2^27 + 1
#define DOUBLE_SPLIT_THRESH 6.69692879491417e+299    // = 2^996 (1023-27)
#define FLOAT_SPLITTER 4097.0                        // = 2^12 + 1
#define FLOAT_SPLIT_THRESH  4.15383748682786e+34     // = 2^115 (127-12)


#include <cmath>
#include <cstdio>
#include <iostream>
#include <string>
#include "cuda_runtime.h"
#include <TNL/Backend/Macros.h>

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

template< typename T = double > //todo remove double
static constexpr T _nan = std::numeric_limits<T>::quiet_NaN();
template< typename T = double >
static constexpr T _inf = std::numeric_limits<T>::infinity();

template< typename T = double >
class alignas(2 * sizeof(T)) Double
{
public:

   private:
   T data[ 2 ];

   __host__ __device__ static constexpr T getNaN();

   __host__ __device__ static constexpr T getInf();

	public:

   //-----DEFINED IN DOUBLECONSTANTS.HPP-----
   __host__ __device__ static constexpr Double<T> _e();

   __host__ __device__ static constexpr Double<T> _log2();

   __host__ __device__ static constexpr Double<T> _log10();

   __host__ __device__ static constexpr Double<T> _nan();

   __host__ __device__ static constexpr Double<T> _inf();

   __host__ __device__ static constexpr T _eps();

   __host__ __device__ static constexpr Double<T> _inv_factor(int idx);

   //----------ASSIGN AND COPY----------------

   __cuda_callable__  Double();

   __cuda_callable__ Double(T hi, T lo);
   __cuda_callable__ Double( int );
   __cuda_callable__ Double( float rhs);
   __cuda_callable__ Double( double rhs);
	__cuda_callable__ Double( const Double< T >&);

   __cuda_callable__ T& operator[]( int idx );
   __cuda_callable__ const T& operator[]( int idx ) const;

   //--------------SELF ADDS AND SUBS-------------
   template< typename U >
   inline  __cuda_callable__ Double < T > &operator+=(const U& a);
	inline __cuda_callable__ Double < T > &operator+=(const Double < T > &a);

	template< typename U >
   inline __cuda_callable__ Double < T > &operator-=(const U& a);
	inline __cuda_callable__ Double < T > &operator-=(const Double < T > &A);

   //UNARY MINUS
   inline __cuda_callable__ Double< T > operator-() const;

   //--------------SELF MULT AND DIVS-------------
   template< typename U >
   inline __cuda_callable__ Double < T > &operator*=(const U& a);
   inline __cuda_callable__ Double < T > &operator*=(const Double < T > &A);

   template< typename U >
   inline __cuda_callable__ Double < T > &operator/=(const U& a);
   inline __cuda_callable__ Double < T > &operator/=(const Double < T > &A);

   //--------------HELP FUNCTIONS-------------

   /* double-double + double-double */
   __cuda_callable__
   static inline Double < T > add(T a, T b);

   __cuda_callable__
   static inline Double < T > ieee_add(const Double< T > &a, const Double< T > &b);

   __cuda_callable__
   static inline Double< T > sloppy_add(const Double< T > &a, const Double< T > &b);

   __cuda_callable__
   static inline Double<T> sloppy_div(const Double<T> &A, const Double<T> &B);

   __cuda_callable__
   static inline Double<T> accurate_div(const Double<T> &A, const Double<T> &B);

   explicit operator T() const;

   __cuda_callable__
   static inline void error(const char *msg);

   __cuda_callable__
   inline bool is_zero() const;

   __cuda_callable__
   inline bool is_one() const;

   __cuda_callable__
   inline bool is_positive() const;

   __cuda_callable__
   inline bool is_negative() const;


}; //------------------------END OF DEFINITION Double<T>---------------------

   template< typename T >
   __cuda_callable__
   inline Double<T> abs(const Double<T> &A);

   template< typename T >
   __cuda_callable__
   inline Double<T> floor(const Double<T> &A);

   template< typename T >
   __cuda_callable__
   inline Double<T> ceil(const Double<T> &A);

//ADDITION

   template<typename T, typename U>
   __cuda_callable__
   inline Double < T > operator+(const Double < T > &A, const U& b);

   template<typename T, typename U>
   __cuda_callable__
   inline Double < T > operator+(const U& b, const Double < T > &A);

   template< typename T >
   __cuda_callable__
   inline Double < T > operator+(const Double < T > &A, const Double < T > &B);

//SUBTRACTION

   template<typename T, typename U>
   __cuda_callable__
   inline Double < T > operator-(const Double < T > &A, const U& b);

   template<typename T, typename U>
   __cuda_callable__
   inline Double < T > operator-(const U& b, const Double < T > &A);

   template< typename T >
   __cuda_callable__
   inline Double < T > operator-(const Double < T > &A, const Double < T > &B);

//MULTIPLICATION

   template<typename T, typename U>
   __cuda_callable__
   inline Double < T > operator*(const Double < T > &A, const U& b);

   template<typename T, typename U>
   __cuda_callable__
   inline Double < T > operator*(const U& b, const Double < T > &A);

   template< typename T >
   __cuda_callable__
   inline Double < T > operator*(const Double < T > &A, const Double < T > &B);

//DIVISION

   template<typename T, typename U>
   __cuda_callable__
   inline Double < T > operator/(const Double < T > &A, const U& b);

   template<typename T, typename U>
   __cuda_callable__
   inline Double < T > operator/(const U& b, const Double < T > &A);

   template< typename T >
   __cuda_callable__
   inline Double < T > operator/(const Double < T > &A, const Double < T > &B);

//-----------------COMPARISON-----------------
//EQUALITY

   template<typename T, typename U>
   __cuda_callable__
   inline bool operator==(const Double<T>&a, const U& b);

   template<typename T, typename U>
   __cuda_callable__
   inline bool operator==(const U& a, const Double<T>&b);

   template< typename T >
   __cuda_callable__
   inline bool operator==(const Double<T>&a, const Double<T>&b);

//LESS OR EQUAL

   template<typename T, typename U>
   __cuda_callable__
   inline bool operator<=(const Double<T>&a, const U& b);

   template<typename T, typename U>
   __cuda_callable__
   inline bool operator<=(const U& a, const Double<T>&b);

   template< typename T >
   __cuda_callable__
   inline bool operator<=(const Double<T>&a, const Double<T>&b);

//GREATER OR EQUAL

   template<typename T, typename U>
   __cuda_callable__
   inline bool operator>=(const Double<T>&a, const U& b);

   template<typename T, typename U>
   __cuda_callable__
   inline bool operator>=(const U& a, const Double<T>&b);

   template< typename T >
   __cuda_callable__
   inline bool operator>=(const Double<T>&a, const Double<T>&b);

//LESS THAN

   template<typename T, typename U>
   __cuda_callable__
   inline bool operator<(const Double<T>&a, const U& b);

   template<typename T, typename U>
   __cuda_callable__
   inline bool operator<(const U& a, const Double<T>&b);

   template< typename T >
   __cuda_callable__
   inline bool operator<(const Double<T>&a, const Double<T>&b);

//GREATER THAN

   template<typename T, typename U>
   __cuda_callable__
   inline bool operator>(const Double<T>&a, const U& b);

   template<typename T, typename U>
   __cuda_callable__
   inline bool operator>(const U& a, const Double<T>&b);

   template< typename T >
   __cuda_callable__
   inline bool operator>(const Double<T>&a, const Double<T>&b);

//NOT EQUAL

   template<typename T, typename U>
   __cuda_callable__
   inline bool operator!=(const Double<T>&a, const U& b);

   template<typename T, typename U>
   __cuda_callable__
   inline bool operator!=(const U& a, const Double<T>&b);

   template< typename T >
   __cuda_callable__
   inline bool operator!=(const Double<T>&a, const Double<T>&b);

//-----------------TRANSCENDENTAL-------------------

//SQR AND POWER

   template< typename T >
   __cuda_callable__
   inline Double<T> npwr(const Double<T> &A, int n);

   template< typename T >
   __cuda_callable__
   inline Double<T> sqr(const Double<T>& A);

   template<typename T, typename U>
   __cuda_callable__
   inline Double<T> sqr(const U& a);

   template< typename T >
   __cuda_callable__
   inline Double<T> operator^( const Double<T>& A, int n);

   template< typename T >
   __cuda_callable__
   inline Double<T> operator^( const Double<T>& A, const Double<T>& B);

   template< typename T >
   __cuda_callable__ Double<T> pow(const Double<T> &A, const Double<T> &B);

   template< typename T >
   __cuda_callable__ Double<T> pow(const Double<T> &A, int n);

//SQRT AND NROOT

   template< typename T >
   __cuda_callable__
   inline Double<T> sqrt(const Double<T> &A);

   template< typename T, typename U >
   __cuda_callable__
   inline Double<T> sqrt(U d);

   template< typename T>
   __cuda_callable__
   inline Double<T> nroot(const Double<T> &A, int n);

//EXP AND LOG

   template< typename T >
   __cuda_callable__
   Double<T> exp(const Double<T> &A);

   template< typename T >
   __cuda_callable__
   Double<T> log(const Double<T> &A);

//----------------HELP FUNCTIONS------------------
   template< typename T >
   __cuda_callable__
   inline T to_T(const Double<T> &A);

// Double<T> * (2.0 ^ exp)
   template< typename T >
   __cuda_callable__
   Double<T> ldexp(const Double<T> &A, int exp);

// Double<T> * T,  where double is a power of 2.
   template< typename T, typename U >
   __cuda_callable__
   Double<T> mul_pwr2(const Double<T> &A, T b);

//TODO: HALF AND INTO COMMON .H
//ulp chyba pri souctu zpet
   template< typename T = double, typename U = double >
   __cuda_callable__
   inline void split(T value, U& high, U& low);

   template< typename T >
   __cuda_callable__
   inline void zeroDouble( T* d );

   template< typename T >
   __cuda_callable__
   inline T quick_two_sum(T a, T b, T &err);

   template< typename T >
   __cuda_callable__
   inline T quick_two_diff(T a, T b, T &err);

   template< typename T >
   __cuda_callable__
   inline T two_sum(T a, T b, T &err);

   template< typename T >
   __cuda_callable__
   inline T two_diff(T a, T b, T &err);

   template< typename T >
   __cuda_callable__
   inline T two_prod(T a, T b, T &err);

   template< typename T >
   __cuda_callable__
   inline T two_sqr(T a, T &err);

   template< typename T > //nearest int
   __cuda_callable__
   inline T nint(T d);

   template< typename T >
   __cuda_callable__
   inline T aint(T d);

}  // namespace TNL::Arithmetics
#include <TNL/Arithmetics/DoubleConst.hpp>
#include <TNL/Arithmetics/Double.hpp>

#endif //TNL_Arithmetics_DOUBLE_H
